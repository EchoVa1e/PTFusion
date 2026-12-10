import argparse
import math
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from timm.optim import param_groups_weight_decay
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from dataloader.training import FusionTrainingDataset
from engine_train import train_one_epoch
from model.checkpoints import initialize_from_mae
from model.ptfusion import build_model
from util.cli import read_config, select_device
from util.fusion_loss import FusionLoss

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "base.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Train PTFusion.")
    parser.add_argument("--config", "--config_path", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="Override the training device in the config.")
    parser.add_argument(
        "--pin-mem",
        "--pin_mem",
        action="store_true",
        help="Pin data loader batches in host memory.",
    )
    parser.add_argument(
        "--no_pin_mem", dest="pin_mem", action="store_false", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS
    )
    return parser, parser.parse_args()


def training_device(requested, local_rank):
    device = select_device(requested)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if device.type != "cuda" or not dist.is_nccl_available():
            raise ValueError(
                "Multi-GPU training requires a CUDA build of PyTorch with NCCL."
            )
        device = torch.device(
            "cuda", int(os.environ.get("LOCAL_RANK", str(local_rank)))
        )
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return device


def training_loaders(config, model, pin_memory):
    input_multiple = math.lcm(model.input_multiple, model.patch_size)
    loaders = {}
    for task in ("VIF", "MEF", "MFF"):
        if config.get(task):
            dataset = FusionTrainingDataset(
                task,
                config[f"{task}_dataset_dict"],
                input_multiple,
                config.get("arbitrary_input_size", False),
            )
            sampler = DistributedSampler(dataset) if dist.is_initialized() else None
            loaders[task] = DataLoader(
                dataset,
                batch_size=config["batch_size"],
                sampler=sampler,
                shuffle=sampler is None,
                num_workers=config["num_workers"],
                pin_memory=pin_memory,
            )
    if not loaders:
        raise ValueError(
            "Enable at least one of VIF, MEF, or MFF in the training config."
        )
    return loaders


def save_checkpoint(model, output_dir, method_name, epoch):
    destination = output_dir / f"checkpoint-{epoch}-{method_name}.pth"
    with NamedTemporaryFile(
        prefix=".checkpoint-", suffix=".tmp", dir=output_dir, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({"model": model.state_dict()}, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def train(config, args):
    device = training_device(args.device or config["device"], args.local_rank)
    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.manual_seed(config["seed"] + rank)
    start = config["load_start_epoch"]
    resume_weights = config.get("ckp_path")
    if not 0 <= start < config["epochs"]:
        raise ValueError("load_start_epoch must be within the configured epoch range.")
    if start and not resume_weights:
        raise ValueError("Set ckp_path when resuming from a later epoch.")

    model = build_model(config)
    loaders = training_loaders(config, model, args.pin_mem)
    initialize_from_mae(
        model, config["pretrain_weight_path"], resume_weights=resume_weights
    )
    model.to(device)
    criterion = FusionLoss(config["warmup_epochs"]).to(device)
    groups = param_groups_weight_decay(model, config["weight_decay"])
    optimizer = torch.optim.AdamW(groups, lr=config["lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    forward_model = model
    if dist.is_initialized():
        forward_model = DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=True
        )

    method_name = config.get("method_name", "PTFusion")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = config.get("log_dir")
    log_context = (
        SummaryWriter(Path(log_dir) / method_name)
        if log_dir and rank == 0
        else nullcontext()
    )
    with log_context as writer:
        for epoch in range(start, config["epochs"]):
            if dist.is_initialized():
                for loader in loaders.values():
                    loader.sampler.set_epoch(epoch)
            train_one_epoch(
                forward_model,
                loaders,
                criterion,
                optimizer,
                scaler,
                device,
                epoch,
                config,
                writer,
            )
            if rank == 0:
                save_checkpoint(model, output_dir, method_name, epoch)


def main():
    parser, args = parse_args()
    try:
        train(read_config(args.config), args)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"PTFusion training: {error}\n")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
