# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from MAE, https://github.com/facebookresearch/mae.
# The MAE-derived code is licensed under CC BY-NC 4.0 (licenses/MAE-LICENSE).

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from util.image import denormalize_image
from util.pos_embed import get_2d_sincos_pos_embed

from .pttr import ConvFusionLayer, PromptTuningTextureRefinement
from .window_attention import RelativePositionBias, WindowBlock


class PTFusion(nn.Module):
    """PTFusion with a MAE ViT-L/16 backbone."""

    patch_size = 16
    position_grid_size = 14
    encoder_depth = 24
    decoder_depth = 8

    def __init__(
        self, *, upsample=True, interval_tau=4, tau_shift_value=2, shift_window_size=14
    ):
        super().__init__()
        if (
            interval_tau < 1
            or self.encoder_depth % interval_tau
            or self.decoder_depth % interval_tau
        ):
            raise ValueError(
                "interval_tau must divide both the encoder and decoder depths."
            )
        if not 0 <= tau_shift_value < interval_tau or shift_window_size < 2:
            raise ValueError(
                "Use 0 <= tau_shift_value < interval_tau and shift_window_size >= 2."
            )

        self.upsample = upsample
        self.interval_tau = interval_tau
        self.tau_shift_value = tau_shift_value
        self.window_size = shift_window_size
        self.input_multiple = (
            shift_window_size * self.patch_size // (2 if upsample else 1)
        )

        encoder_dim, decoder_dim = 1024, 512
        num_tokens, dictionary_dim, num_heads = 64, 256, 16
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        num_positions = self.position_grid_size**2 + 1

        self.patch_embed = PatchEmbed(self.patch_size, encoder_dim)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_positions, encoder_dim), requires_grad=False
        )
        self.udir = nn.Parameter(torch.randn(num_tokens, dictionary_dim))
        self.en_relative_position = nn.ModuleList(
            RelativePositionBias(shift_window_size, num_heads)
            for _ in range(self.encoder_depth // 2)
        )
        self.blocks = nn.ModuleList(
            WindowBlock(encoder_dim, num_heads, norm_layer)
            for _ in range(self.encoder_depth)
        )
        self.norm = norm_layer(encoder_dim)
        encoder_groups = self.encoder_depth // interval_tau
        self.blocks_PTTR = nn.ModuleList(
            PromptTuningTextureRefinement(
                encoder_dim, dictionary_dim, num_tokens, reconstruction_weight=0.1
            )
            for _ in range(encoder_groups)
        )
        self.FusionLayer = nn.ModuleList(
            ConvFusionLayer(encoder_dim) for _ in range(encoder_groups)
        )
        self.Alpha_encoder = nn.Parameter(torch.full((encoder_groups,), 0.5))

        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_positions, decoder_dim), requires_grad=False
        )
        self.de_relative_position = nn.ModuleList(
            RelativePositionBias(shift_window_size, num_heads)
            for _ in range(self.decoder_depth // 2)
        )
        self.decoder_blocks = nn.ModuleList(
            WindowBlock(decoder_dim, num_heads, norm_layer)
            for _ in range(self.decoder_depth)
        )
        decoder_groups = self.decoder_depth // interval_tau
        self.decoder_blocks_PTTR = nn.ModuleList(
            PromptTuningTextureRefinement(
                decoder_dim, dictionary_dim, num_tokens, reconstruction_weight=1.0
            )
            for _ in range(decoder_groups)
        )
        self.de_FusionLayer = nn.ModuleList(
            ConvFusionLayer(decoder_dim) for _ in range(decoder_groups)
        )
        self.Alpha_decoder = nn.Parameter(torch.full((decoder_groups,), 0.5))
        self.decoder_norm = norm_layer(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_size**2 * 3)
        self.initialize_weights()

    @torch.no_grad()
    def initialize_weights(self):
        for positions in (self.pos_embed, self.decoder_pos_embed):
            embedding = get_2d_sincos_pos_embed(
                positions.shape[-1], self.position_grid_size, cls_token=True
            )
            positions.copy_(torch.from_numpy(embedding).float().unsqueeze(0))
        weight = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(weight.flatten(1))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer):
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _positions(self, positions, height, width):
        grid = self.position_grid_size
        positions = positions[:, 1:].reshape(1, grid, grid, -1).permute(0, 3, 1, 2)
        # Preserve the positional layout used to train the released architecture.
        positions = F.interpolate(
            positions, size=(width, height), mode="bilinear", align_corners=False
        )
        return positions.flatten(2).transpose(1, 2)

    def _forward_stage(
        self,
        first,
        second,
        dictionary,
        height,
        width,
        blocks,
        positions,
        refinements,
        fusions,
        alphas,
        prompts,
    ):
        for index, block in enumerate(blocks):
            bias = positions[index // 2]()
            shift = self.window_size // 2 if index % 2 else 0
            first = block(first, bias, height, width, self.window_size, shift)
            second = block(second, bias, height, width, self.window_size, shift)

            if (
                index + self.tau_shift_value
            ) % self.interval_tau == self.interval_tau - 1:
                group = index // self.interval_tau
                # Fourier transforms and dictionary updates run in FP32 under autocast.
                with torch.autocast(device_type=first.device.type, enabled=False):
                    first, second, dictionary, first_prompt, second_prompt = (
                        refinements[group](
                            first.float(), second.float(), dictionary, height, width
                        )
                    )
                if prompts is not None:
                    prompts[0].append(first_prompt)
                    prompts[1].append(second_prompt)
                fused = fusions[group](first + second, height, width)
                alpha = alphas[group]
                first = fused * alpha + (1 - alpha) * first
                second = fused * alpha + (1 - alpha) * second
        return first, second, dictionary

    def forward(self, first, second, *, return_prompts=False):
        """Fuse normalized RGB tensors and return a float image in [0, 1]."""
        if first.ndim != 4 or first.shape[1] != 3 or first.shape != second.shape:
            raise ValueError(
                "Expected two RGB tensors with the same (batch, 3, height, width) shape."
            )
        batch, _, height, width = first.shape
        if (
            not height
            or not width
            or height % self.input_multiple
            or width % self.input_multiple
        ):
            raise ValueError(
                f"Image height and width must be positive multiples of {self.input_multiple}."
            )
        input_size = height, width
        if self.upsample:
            first = F.interpolate(
                first, scale_factor=2, mode="bilinear", align_corners=False
            )
            second = F.interpolate(
                second, scale_factor=2, mode="bilinear", align_corners=False
            )
        first, (height, width) = self.patch_embed(first)
        second, _ = self.patch_embed(second)
        positions = self._positions(self.pos_embed, height, width)
        dictionary = self.udir.repeat(batch, 1, 1)

        encoder_prompts = ([], []) if return_prompts else None
        first, second, dictionary = self._forward_stage(
            first + positions,
            second + positions,
            dictionary,
            height,
            width,
            self.blocks,
            self.en_relative_position,
            self.blocks_PTTR,
            self.FusionLayer,
            self.Alpha_encoder,
            encoder_prompts,
        )
        positions = self._positions(self.decoder_pos_embed, height, width)
        first = self.decoder_embed(self.norm(first)) + positions
        second = self.decoder_embed(self.norm(second)) + positions
        decoder_prompts = ([], []) if return_prompts else None
        first, _, _ = self._forward_stage(
            first,
            second,
            dictionary,
            height,
            width,
            self.decoder_blocks,
            self.de_relative_position,
            self.decoder_blocks_PTTR,
            self.de_FusionLayer,
            self.Alpha_decoder,
            decoder_prompts,
        )

        patches = self.decoder_pred(self.decoder_norm(first))
        patches = patches.reshape(
            batch, height, width, self.patch_size, self.patch_size, 3
        )
        image = patches.permute(0, 5, 1, 3, 2, 4).reshape(
            batch, 3, height * self.patch_size, width * self.patch_size
        )
        if self.upsample:
            image = F.interpolate(image, size=input_size, mode="nearest")
        image = denormalize_image(image)
        if return_prompts:
            return image, (encoder_prompts, decoder_prompts)
        return image


class PatchEmbed(nn.Module):
    def __init__(self, patch_size, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, image):
        patches = self.proj(image)
        return patches.flatten(2).transpose(1, 2), patches.shape[-2:]


def build_model(config):
    model_type = config.get("model_type", "ptfusion_vit_large_patch16")
    if model_type not in {
        "ptfusion_vit_large_patch16",
        "mae_vit_large_patch16",
        "mae_vit_large_patch16_dec512d8b",
    }:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Use ptfusion_vit_large_patch16."
        )
    return PTFusion(
        upsample=config.get("upsample", True),
        interval_tau=config.get("interval_tau", 4),
        tau_shift_value=config.get("tau_shift_value", 2),
        shift_window_size=config.get("shift_window_size", 14),
    )
