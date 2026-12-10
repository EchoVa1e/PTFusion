# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from MAE, https://github.com/facebookresearch/mae.
# The MAE-derived code is licensed under CC BY-NC 4.0 (licenses/MAE-LICENSE).

import numpy as np


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    coords = np.arange(grid_size, dtype=np.float32)
    width, height = np.meshgrid(coords, coords)
    embedding = np.concatenate(
        [_sincos(embed_dim // 2, width), _sincos(embed_dim // 2, height)], axis=1
    )
    if cls_token:
        embedding = np.concatenate([np.zeros((1, embed_dim)), embedding], axis=0)
    return embedding


def _sincos(embed_dim, positions):
    frequency = np.arange(embed_dim // 2, dtype=np.float64)
    frequency /= embed_dim / 2
    frequency = 1 / 10000**frequency
    angles = np.einsum("m,d->md", positions.reshape(-1), frequency)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)
