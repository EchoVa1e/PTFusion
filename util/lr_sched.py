# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from MAE, https://github.com/facebookresearch/mae.
# The MAE-derived code is licensed under CC BY-NC 4.0 (licenses/MAE-LICENSE).

import math


def adjust_learning_rate(optimizer, epoch, config):
    warmup = config["warmup_epochs"]
    if epoch < warmup:
        rate = config["lr"] * epoch / warmup
    else:
        progress = (epoch - warmup) / (config["epochs"] - warmup)
        rate = config["min_lr"] + (config["lr"] - config["min_lr"]) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = rate * group.get("lr_scale", 1)
    return rate
