import torch
from timm.layers import Mlp, trunc_normal_
from torch import nn


def window_partition(features, window_size):
    batch, height, width, channels = features.shape
    features = features.reshape(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return features.permute(0, 1, 3, 2, 4, 5).reshape(
        -1, window_size, window_size, channels
    )


def window_reverse(windows, window_size, height, width):
    windows = windows.reshape(
        -1,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        windows.shape[-1],
    )
    return windows.permute(0, 1, 3, 2, 4, 5).reshape(
        -1, height, width, windows.shape[-1]
    )


class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, position_bias):
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, channels // self.num_heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = (attention + position_bias).softmax(dim=-1)
        return self.proj(
            (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        )


class RelativePositionBias(nn.Module):
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        relative_size = 2 * window_size - 1
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(relative_size**2, num_heads)
        )
        coords = torch.arange(window_size)
        grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij")).flatten(1)
        offsets = grid[:, :, None] - grid[:, None, :] + window_size - 1
        self.register_buffer(
            "relative_position_index", offsets[0] * relative_size + offsets[1]
        )
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self):
        size = self.window_size**2
        bias = self.relative_position_bias_table[self.relative_position_index.flatten()]
        return bias.reshape(size, size, -1).permute(2, 0, 1).contiguous().unsqueeze(0)


class WindowBlock(nn.Module):
    def __init__(self, dim, num_heads, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(dim, num_heads, qkv_bias=True)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=4 * dim)

    def forward(self, x, position_bias, height, width, window_size, shift_size):
        channels = x.shape[-1]
        x = x.reshape(-1, height, width, channels)
        if shift_size:
            x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
        x = window_partition(x, window_size).reshape(-1, window_size**2, channels)
        x = x + self.attn(self.norm1(x), position_bias)
        x = window_reverse(x, window_size, height, width)
        if shift_size:
            x = torch.roll(x, shifts=(shift_size, shift_size), dims=(1, 2))
        x = x.reshape(-1, height * width, channels)
        return x + self.mlp(self.norm2(x))
