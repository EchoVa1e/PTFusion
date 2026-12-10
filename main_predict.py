import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from dataloader.dataloader_evaluate import ImagePair, benchmark_pairs, paired_folders
from model.checkpoints import load_fusion_weights
from model.ptfusion import build_model
from util.cli import read_config, select_device
from util.image import normalize_image, read_rgb, restore_visible_chroma

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "predict.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fuse registered image pairs with PTFusion."
    )
    parser.add_argument("--config", "--config_path", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--checkpoint", type=Path, help="Path to a PTFusion checkpoint."
    )
    parser.add_argument("--source-a", type=Path, help="First input image or directory.")
    parser.add_argument(
        "--source-b", type=Path, help="Second input image or directory."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image for file inputs or directory for batch inputs.",
    )
    parser.add_argument(
        "--device", help="auto, cpu, cuda, or a CUDA device such as cuda:0."
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        help="Tile side length for large images. Use 0 for whole-image inference.",
    )
    parser.add_argument(
        "--vif-color",
        action="store_true",
        help="For visible–infrared inputs, keep the Cb and Cr channels of source A.",
    )
    return parser, parser.parse_args()


def checkpoint_jobs(config, override):
    path = override or config.get("checkpoint")
    if path:
        return [(Path(path), Path())]
    legacy_names = config.get("ckpt_dict") or {}
    if legacy_names:
        details = config.get("more_detail")
        directory = Path(config.get("chkpt_dir", "checkpoints"))
        return [
            (
                directory / name,
                Path(f"{Path(name).name}_{details}" if details else Path(name).stem),
            )
            for name in legacy_names
        ]
    raise ValueError(
        "Provide a PTFusion checkpoint using --checkpoint or the config file."
    )


@torch.inference_mode()
def fuse_pair(model, pair, device, tile_size, *, vif_color=False):
    first, second = read_rgb(pair.first), read_rgb(pair.second)
    if first.size != second.size:
        raise ValueError(
            f"Input sizes differ for {pair.first} ({first.size}) and {pair.second} ({second.size})."
        )
    width, height = first.size
    if tile_size and min(height, width) > tile_size:
        prediction = torch.empty(3, height, width)
        for y in range(0, height, tile_size):
            top = min(y, height - tile_size)
            for x in range(0, width, tile_size):
                left = min(x, width - tile_size)
                box = left, top, left + tile_size, top + tile_size
                fused = _predict(model, first.crop(box), second.crop(box), device)
                prediction[:, top : top + tile_size, left : left + tile_size] = fused
    else:
        multiple = model.input_multiple
        padded_height = ((height + multiple - 1) // multiple) * multiple
        padded_width = ((width + multiple - 1) // multiple) * multiple
        resize_to = [padded_height, padded_width]
        prediction = _predict(
            model, TF.resize(first, resize_to), TF.resize(second, resize_to), device
        )
        prediction = TF.resize(prediction, [height, width], antialias=False)
    pixels = prediction.permute(1, 2, 0).mul(255).to(torch.uint8).numpy()
    fused = Image.fromarray(pixels)
    if pair.visible_infrared or vif_color:
        fused = restore_visible_chroma(fused, first)
    return fused


def _predict(model, first, second, device):
    first = normalize_image(first).unsqueeze(0).to(device)
    second = normalize_image(second).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        fused = model(first, second)
    return fused[0].cpu()


def prediction_inputs(args, config):
    output_dir = Path(config.get("output_dir", config.get("result_path", "results")))
    if args.source_a or args.source_b:
        if args.source_a is None or args.source_b is None:
            raise ValueError("Pass both --source-a and --source-b.")
        if not args.source_a.exists() or not args.source_b.exists():
            raise FileNotFoundError(
                f"Could not find both inputs at {args.source_a} and {args.source_b}."
            )
        if args.source_a.is_file() and args.source_b.is_file():
            destination = args.output or output_dir / args.source_a.name
            return [
                ImagePair(args.source_a, args.source_b, Path(destination.name))
            ], destination.parent
        if args.source_a.is_dir() and args.source_b.is_dir():
            return paired_folders(
                args.source_a, args.source_b
            ), args.output or output_dir
        raise ValueError(
            "Both sources must be image files or both must be directories."
        )

    datasets = config.get("datasets", config.get("EvalDataSet")) or {}
    if not datasets:
        raise ValueError(
            "Pass two source images or directories, or configure a benchmark under datasets."
        )
    if not isinstance(datasets, dict):
        raise TypeError(
            "Configure datasets as a mapping from dataset names to directories."
        )
    return benchmark_pairs(datasets), args.output or output_dir


def main():
    parser, args = parse_args()
    try:
        config = read_config(args.config)
        pairs, output_dir = prediction_inputs(args, config)
        device = select_device(args.device or config.get("device", "auto"))
        tile_size = args.tile_size
        if tile_size is None:
            tile_size = config.get("tile_size", 448 if config.get("hasWindows") else 0)
        jobs = checkpoint_jobs(config, args.checkpoint)

        for checkpoint, subdir in jobs:
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"PTFusion checkpoint not found at {checkpoint}. Pass --checkpoint to select one."
                )
            model = build_model(config)
            if tile_size < 0 or tile_size % model.input_multiple:
                raise ValueError(
                    f"Tile size must be 0 or a positive multiple of {model.input_multiple}."
                )
            load_fusion_weights(model, checkpoint)
            model.to(device).eval()
            destination = output_dir / subdir
            for pair in pairs:
                output = destination / pair.output
                if output.resolve() in {pair.first.resolve(), pair.second.resolve()}:
                    raise ValueError(
                        f"The output path would overwrite a source image: {output}."
                    )
                image = fuse_pair(
                    model, pair, device, tile_size, vif_color=args.vif_color
                )
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output)
            print(
                f"Fused {len(pairs)} image pair(s) on {device} with {checkpoint.name}. Saved to {destination}."
            )
            del model
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"PTFusion: {error}\n")


if __name__ == "__main__":
    main()
