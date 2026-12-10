from math import exp

import torch
from torch import nn
from torch.nn import functional as F

from util.image import denormalize_image


def _sobel_filters(outer, center):
    horizontal = torch.tensor(
        [[-outer, 0, outer], [-center, 0, center], [-outer, 0, outer]]
    )
    vertical = torch.tensor(
        [[outer, center, outer], [0, 0, 0], [-outer, -center, -outer]]
    )
    return torch.stack((horizontal, vertical)).reshape(2, 1, 3, 3)


def _ssim(prediction, target, window):
    channels = prediction.shape[1]
    kernel = window.expand(channels, 1, -1, -1)
    pred_mean = F.conv2d(prediction, kernel, padding=5, groups=channels)
    target_mean = F.conv2d(target, kernel, padding=5, groups=channels)
    pred_var = (
        F.conv2d(prediction.square(), kernel, padding=5, groups=channels)
        - pred_mean.square()
    )
    target_var = (
        F.conv2d(target.square(), kernel, padding=5, groups=channels)
        - target_mean.square()
    )
    cross = (
        F.conv2d(prediction * target, kernel, padding=5, groups=channels)
        - pred_mean * target_mean
    )
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * pred_mean * target_mean + c1) * (2 * cross + c2)) / (
        (pred_mean.square() + target_mean.square() + c1) * (pred_var + target_var + c2)
    )
    return score.mean()


def _mef_ssim(prediction, first, second, window):
    # Keep the original training loss convention of stacking the batch along height.
    _, channels, _, width = prediction.shape
    images = [
        image.transpose(0, 1).reshape(channels, -1, width)
        for image in (prediction, first, second)
    ]
    pred = images[0].unsqueeze(0)
    exposures = torch.stack(images[1:])
    kernel = window.expand(1, channels, -1, -1).contiguous() / channels
    padding = window.shape[-1] // 2

    pred_mean = F.conv2d(pred, kernel, padding=padding).reshape(-1, width)
    pred_var = (
        F.conv2d(pred.square(), kernel, padding=padding).reshape_as(pred_mean)
        - pred_mean.square()
    )
    means = F.conv2d(exposures, kernel, padding=padding).reshape(2, -1, width)
    variances = (
        F.conv2d(exposures.square(), kernel, padding=padding).reshape_as(means)
        - means.square()
    )
    cross = (
        F.conv2d(
            pred.expand_as(exposures) * exposures, kernel, padding=padding
        ).reshape_as(means)
        - pred_mean * means
    )
    c1, c2 = 0.01**2, 0.03**2
    contrast = (2 * cross + c2) / (pred_var + variances + c2)
    best_exposure = variances.argmax(dim=0, keepdim=True)
    contrast = contrast.gather(0, best_exposure).mean()

    global_means = means.flatten(1).mean(dim=1)
    local_weight = torch.exp(-((means - 0.5).square()) / 0.08)
    global_weight = torch.exp(-((global_means - 0.5).square()) / 0.08)[:, None, None]
    weights = global_weight * local_weight
    target_mean = (weights * means).sum(dim=0) / weights.sum(dim=0)
    luminance = (2 * pred_mean * target_mean + c1) / (
        pred_mean.square() + target_mean.square() + c1
    )
    return luminance.mean() * contrast


def _prompt_loss(prompts):
    losses = []
    for first, second in prompts:
        combined = torch.stack(first) + torch.stack(second)
        losses.append(F.mse_loss(combined, torch.ones_like(combined)))
    return 0.75 * losses[0] + 0.25 * losses[1]


class FusionLoss(nn.Module):
    def __init__(self, warmup_epochs):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.register_buffer("rgb_sobel", _sobel_filters(0.2, 1.0).repeat(1, 3, 1, 1))
        self.register_buffer("gray_sobel", _sobel_filters(1.0, 2.0))
        self.register_buffer("ssim_window", self._gaussian_window(1.5))
        self.register_buffer("mef_window", self._gaussian_window(11 / 6))

    @staticmethod
    def _gaussian_window(sigma):
        weights = torch.tensor(
            [exp(-(offset**2) / (2 * sigma**2)) for offset in range(-5, 6)]
        )
        weights /= weights.sum()
        return torch.outer(weights, weights).view(1, 1, 11, 11)

    def _signed_gradients(self, image):
        return F.conv2d(image, self.rgb_sobel[0:1], padding=1) + F.conv2d(
            image, self.rgb_sobel[1:2], padding=1
        )

    def _max_gradient_loss(self, prediction, first, second=None):
        first_gradient = self._signed_gradients(first)
        if second is not None:
            second_gradient = self._signed_gradients(second)
            first_gradient = torch.where(
                first_gradient.abs() >= second_gradient.abs(),
                first_gradient,
                second_gradient,
            )
        return 3 * F.l1_loss(self._signed_gradients(prediction), first_gradient)

    def _patch_gradient(self, image):
        red, green, blue = image.unbind(dim=1)
        gray = (0.2989 * red + 0.587 * green + 0.114 * blue).unsqueeze(1)
        dx = F.conv2d(gray, self.gray_sobel[0:1], padding=1)
        dy = F.conv2d(gray, self.gray_sobel[1:2], padding=1)
        return F.max_pool2d(dx.abs() + dy.abs(), kernel_size=16, stride=16)

    def forward(self, prediction, first, second, prompts, task, epoch):
        first, second = denormalize_image(first), denormalize_image(second)
        prompt = _prompt_loss(prompts)
        warmup = epoch < self.warmup_epochs
        if task == "MFF":
            choose_first = self._patch_gradient(first) >= self._patch_gradient(second)
            choose_first = choose_first.repeat_interleave(16, dim=-2).repeat_interleave(
                16, dim=-1
            )
            target = torch.where(choose_first, first, second)
            pixel = F.l1_loss(prediction, target)
            ssim = 1 - _ssim(prediction, target, self.ssim_window)
            if warmup:
                return {
                    "loss": pixel + 20 * prompt + ssim,
                    "pixel_loss": pixel,
                    "ssim_loss": ssim,
                    "prompt_loss": prompt,
                }
            gradient = self._max_gradient_loss(prediction, target)
            return {
                "loss": 5 * (gradient + pixel) + 20 * prompt + ssim,
                "pixel_loss": pixel,
                "ssim_loss": ssim,
                "max_grad_loss": gradient,
                "prompt_loss": prompt,
            }

        pixel = 3 * F.l1_loss(prediction, (first + second) / 2)
        if task == "MEF" and not warmup:
            mef = 1 - _mef_ssim(prediction, first, second, self.mef_window)
            gradient = self._max_gradient_loss(prediction, first, second)
            return {
                "loss": 1.2 * (gradient + 20 * prompt + mef + pixel),
                "pixel_loss": pixel,
                "MEF_SSIM_loss": mef,
                "max_grad_loss": gradient,
                "prompt_loss": prompt,
            }

        first_ssim = 1 - _ssim(prediction, first, self.ssim_window)
        second_ssim = 1 - _ssim(prediction, second, self.ssim_window)
        ssim = (first_ssim + second_ssim) / 2
        if warmup:
            metrics = {
                "loss": pixel + 20 * prompt + ssim,
                "pixel_loss": pixel,
                "prompt_loss": prompt,
            }
            if task == "MEF":
                metrics["ssim_loss"] = ssim
            return metrics

        gradient = self._max_gradient_loss(prediction, first, second)
        pixel = F.l1_loss(prediction, torch.maximum(first, second))
        return {
            "loss": 5 * gradient + 10 * pixel + 20 * prompt + 0.5 * ssim,
            "ssim_loss": ssim,
            "max_grad_loss": gradient,
            "max_pixel_loss": pixel,
            "prompt_loss": prompt,
        }
