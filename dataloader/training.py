import math
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as TF

from dataloader.dataloader_evaluate import ImagePair, paired_folders
from util.image import normalize_image, read_rgb

TRAINING_FOLDERS = {
    "VIF": {
        "LLVIP": ("visible/train", "infrared/train"),
        "M3FD": ("vi", "ir"),
        "M3FD_DET": ("vi", "ir"),
        "MSRS": ("train/vi", "train/ir"),
    },
    "MEF": {"SCIE": ("oe", "ue")},
    "MFF": {"MFI-WHU": ("source_2", "source_1"), "RealMFF": ("imageB", "imageA")},
}
CROP_SCALES = {"VIF": (0.81, 1.0), "MEF": (0.2, 1.0), "MFF": (0.64, 1.0)}


class FusionTrainingDataset(Dataset):
    def __init__(self, task, datasets, input_multiple, arbitrary_input_size=False):
        self.pairs = []
        self.input_multiple = input_multiple
        self.arbitrary_input_size = task == "VIF" and arbitrary_input_size
        self.crop_scale = CROP_SCALES[task]
        for name, root in datasets.items():
            if name not in TRAINING_FOLDERS[task]:
                raise ValueError(f"Unsupported {task} training dataset {name!r}.")
            first, second = (
                Path(root) / folder for folder in TRAINING_FOLDERS[task][name]
            )
            if name == "RealMFF":
                pairs = paired_folders(second, first, second_name=_realmff_far_name)
                self.pairs.extend(
                    ImagePair(pair.second, pair.first, pair.output) for pair in pairs
                )
            elif task == "MFF":
                pairs = paired_folders(second, first)
                self.pairs.extend(
                    ImagePair(pair.second, pair.first, pair.output) for pair in pairs
                )
            else:
                self.pairs.extend(paired_folders(first, second))
        if not self.pairs:
            raise ValueError(f"Configure at least one training dataset for {task}.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        first, second = read_rgb(pair.first), read_rgb(pair.second)
        if first.size != second.size:
            raise ValueError(
                f"Training pair dimensions differ for {pair.first} and {pair.second}."
            )
        width, height = first.size if self.arbitrary_input_size else (448, 448)
        size = [
            math.ceil(length / self.input_multiple) * self.input_multiple
            for length in (height, width)
        ]
        crop = RandomResizedCrop.get_params(
            first, scale=self.crop_scale, ratio=(3 / 4, 4 / 3)
        )
        first = TF.resized_crop(first, *crop, size, InterpolationMode.BICUBIC)
        second = TF.resized_crop(second, *crop, size, InterpolationMode.BICUBIC)
        if torch.rand(1).item() < 0.5:
            first, second = TF.hflip(first), TF.hflip(second)
        return normalize_image(first), normalize_image(second)


def _realmff_far_name(path):
    return f"{path.stem.split('_', 1)[0]}_B.png"
