import torch
from torch import nn
from torch.nn import functional as F

from .dca import DCA
from .trm import LFM


class ConvFusionLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.conv2 = nn.Conv2d(dim // 4, dim // 4, 3, bias=False, padding=1)
        self.conv3 = nn.Conv2d(dim // 4, dim, 1, bias=False)

    def forward(self, tokens, height, width):
        batch, _, channels = tokens.shape
        spatial = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        spatial = self.conv3(self.conv2(self.conv1(spatial)))
        return spatial.flatten(2).transpose(1, 2)


class PromptTuningTextureRefinement(nn.Module):
    def __init__(self, dim, dictionary_dim, num_tokens, reconstruction_weight):
        super().__init__()
        self.dimReduction1 = nn.Linear(2 * dim, dictionary_dim, bias=False)
        self.dca1 = DCA(dictionary_dim, num_tokens)
        self.texture_refinement = LFM()
        self.norm1 = nn.LayerNorm(2 * dim)
        self.norm2 = nn.LayerNorm(dictionary_dim)
        self.norm3 = nn.InstanceNorm1d(num_tokens, affine=True)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.sigma = nn.Parameter(torch.zeros(num_tokens, 1))
        self.mlp_inter = nn.Linear(dictionary_dim, dim, bias=False)
        self.hf_linears = nn.ModuleList(
            nn.Linear(dictionary_dim, dictionary_dim) for _ in range(5)
        )
        self.reconstruction_weight = reconstruction_weight

    def refine_texture(self, features, height, width):
        batch, tokens, channels = features.shape
        tile_height = (height + 3) // 4
        tile_width = (width + 3) // 4
        spatial = features.reshape(batch, height, width, channels)
        padded = F.pad(
            spatial, (0, 0, 0, 4 * tile_width - width, 0, 4 * tile_height - height)
        )
        tiles = padded.reshape(batch, 4, tile_height, 4, tile_width, channels)
        tiles = tiles.permute(0, 1, 3, 2, 4, 5).reshape(
            -1, tile_height, tile_width, channels
        )
        mask, reconstructed = self.texture_refinement(
            tiles.permute(0, 3, 1, 2), tiles_per_image=16
        )
        refined = tiles.clone()
        # The learned projections are assigned to selected tiles in raster order.
        for rank, tile_index in enumerate(
            mask.flatten().nonzero(as_tuple=True)[0].tolist()
        ):
            layer = self.hf_linears[rank % len(self.hf_linears)]
            refined[tile_index] = layer(
                tiles[tile_index]
                + self.reconstruction_weight * reconstructed[tile_index]
            )

        refined = refined.reshape(batch, 4, 4, tile_height, tile_width, channels)
        refined = refined.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, 4 * tile_height, 4 * tile_width, channels
        )
        refined = refined[:, :height, :width, :].reshape(batch, tokens, channels)
        return self.mlp_inter(refined)

    def forward(self, first, second, dictionary, height, width):
        features = self.norm1(torch.cat((first, second), dim=-1))
        features = self.norm2(self.dimReduction1(features))
        texture = self.refine_texture(features, height, width)

        features, attention = self.dca1(features, dictionary)
        update = self.norm3(attention.transpose(-1, -2)).softmax(dim=-1)
        gate = self.sigma.sigmoid()
        dictionary = gate * dictionary + (1 - gate) * torch.einsum(
            "btn,bnc->btc", update, features
        )

        first_prompt, second_prompt = features.chunk(2, dim=-1)
        first_prompt = self.gap(first_prompt).sigmoid()
        second_prompt = self.gap(second_prompt).sigmoid()
        first = first_prompt * (first + 0.5 * texture)
        second = second_prompt * (second + 0.5 * texture)
        return first, second, dictionary, first_prompt, second_prompt
