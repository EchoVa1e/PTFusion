# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from MAE, https://github.com/facebookresearch/mae.
# The MAE-derived code is licensed under CC BY-NC 4.0 (licenses/MAE-LICENSE).

import torch
from torch import distributed as dist

from util.lr_sched import adjust_learning_rate


def train_one_epoch(
    model, loaders, criterion, optimizer, scaler, device, epoch, config, log_writer=None
):
    model.train()
    primary, *secondary = loaders
    main_loader = loaders[primary]
    other_loaders = {task: iter(loaders[task]) for task in secondary}
    for step, primary_batch in enumerate(main_loader):
        progress = epoch + step / len(main_loader)
        learning_rate = adjust_learning_rate(optimizer, progress, config)
        losses = {}
        for task, loader in loaders.items():
            if task == primary:
                first, second = primary_batch
            else:
                try:
                    first, second = next(other_loaders[task])
                except StopIteration:
                    other_loaders[task] = iter(loader)
                    first, second = next(other_loaders[task])

            first = first.to(device, non_blocking=True)
            second = second.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                prediction, prompts = model(first, second, return_prompts=True)
            task_losses = criterion(prediction, first, second, prompts, task, epoch)
            scaler.scale(task_losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            losses[task] = {key: value.detach() for key, value in task_losses.items()}

        total = sum(metrics["loss"] for metrics in losses.values())
        distributed = dist.is_initialized()
        if distributed:
            dist.all_reduce(total)
            total /= dist.get_world_size()
        if not distributed or dist.get_rank() == 0:
            total = total.item()
            print(
                f"Epoch {epoch} [{step + 1}/{len(main_loader)}] loss={total:.5f} lr={learning_rate:.3e}"
            )
            if log_writer is not None:
                log_step = int(progress * 1000)
                log_writer.add_scalar("train/loss", total, log_step)
                for task, metrics in losses.items():
                    for key, value in metrics.items():
                        if key != "loss":
                            log_writer.add_scalar(
                                f"{task}/{key}", value.item(), log_step
                            )
