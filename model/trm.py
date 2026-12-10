import torch
from torch import nn


class LFM(nn.Module):
    """Select the highest-scoring tiles after local Fourier reconstruction."""

    def forward(self, tiles, tiles_per_image, sigma=5, k_low=0.5, k_high=4.5):
        height, width = tiles.shape[-2:]
        y = torch.arange(height, device=tiles.device) - height // 2
        x = torch.arange(width, device=tiles.device) - width // 2
        distance = (y[:, None].square() + x[None, :].square()).float()
        gaussian = torch.exp(-distance / (2 * sigma**2))
        gain = k_low + (k_high - k_low) * (1 - gaussian)

        spectrum = torch.fft.fft2(tiles, dim=(-2, -1))
        magnitude = torch.fft.fftshift(spectrum.abs(), dim=(-2, -1))
        adjusted = torch.fft.ifftshift(magnitude * gain, dim=(-2, -1))
        reconstructed = torch.fft.ifft2(
            adjusted * torch.exp(1j * spectrum.angle())
        ).real

        scores = reconstructed.mean(dim=1).mean(dim=(1, 2)).reshape(-1, tiles_per_image)
        selected = scores.topk(int(tiles_per_image * 0.35), dim=1, sorted=False).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
        return mask, reconstructed.permute(0, 2, 3, 1)
