from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".pgm",
    ".png",
    ".ppm",
    ".tif",
    ".tiff",
    ".webp",
}
BENCHMARK_FOLDERS = {
    "LLVIP": ("visible/test", "infrared/test"),
    "LLVIP_Test": ("visible/test", "infrared/test"),
    "MandP": ("vi", "ir"),
    "M3FD": ("vi", "ir"),
    "TNO": ("vi", "ir"),
    "SCIE_test": ("oe", "ue"),
    "PCLT20K": ("PET", "CT"),
    "PET-MRI": ("PET", "MRI"),
}
VISIBLE_INFRARED_DATASETS = {"LLVIP", "LLVIP_Test", "TNO", "M3FD"}


@dataclass(frozen=True)
class ImagePair:
    first: Path
    second: Path
    output: Path
    visible_infrared: bool = False


def image_files(directory):
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def paired_folders(
    first, second, *, second_name=None, subdir=Path(), visible_infrared=False
):
    first, second = Path(first), Path(second)
    if not first.is_dir() or not second.is_dir():
        raise FileNotFoundError(
            f"Expected two image directories at {first} and {second}."
        )
    pairs = []
    for path in image_files(first):
        other = second / (second_name(path) if second_name else path.name)
        if not other.is_file():
            raise FileNotFoundError(f"No matching image for {path}. Expected {other}.")
        pairs.append(ImagePair(path, other, subdir / path.name, visible_infrared))
    if not pairs:
        raise ValueError(f"No supported image files in {first}.")
    return pairs


def benchmark_pairs(datasets):
    pairs = []
    for name, directory in datasets.items():
        root = Path(directory)
        subdir = Path(name)
        if name in BENCHMARK_FOLDERS:
            first, second = BENCHMARK_FOLDERS[name]
            pairs.extend(
                paired_folders(
                    root / first,
                    root / second,
                    subdir=subdir,
                    visible_infrared=name in VISIBLE_INFRARED_DATASETS,
                )
            )
        elif name == "Lytro":
            for first in image_files(root / "BB"):
                stem = first.stem
                if stem.endswith(("-B", "-b")):
                    prefix, suffix = stem[:-1], stem[-1]
                    second = (
                        root
                        / "AA"
                        / (prefix + ("A" if suffix == "B" else "a") + first.suffix)
                    )
                    if not second.is_file():
                        raise FileNotFoundError(
                            f"No matching image for {first}. Expected {second}."
                        )
                    pairs.append(ImagePair(first, second, subdir / first.name))
        elif (
            name == "MFF"
            and (root / "source_1").is_dir()
            and (root / "source_2").is_dir()
        ):
            pairs.extend(
                paired_folders(root / "source_1", root / "source_2", subdir=subdir)
            )
        elif name in {"MEFB", "MEF", "MFF"}:
            input_dir = root / "input"
            for group in sorted(path for path in input_dir.iterdir() if path.is_dir()):
                pairs.extend(_grouped_pairs(group, subdir / group.name))
        else:
            raise ValueError(
                f"Unsupported evaluation dataset {name!r}. Pass two image folders directly instead."
            )
    if not pairs:
        raise ValueError("No evaluation image pairs were found.")
    return pairs


def _grouped_pairs(directory, subdir):
    paths = image_files(directory)
    by_name = {path.name.casefold(): path for path in paths}
    for first in paths:
        if first.stem.lower().endswith("_b"):
            second_name = first.stem[:-1] + "a" + first.suffix
            second = by_name.get(second_name.casefold())
            if second is None:
                raise FileNotFoundError(
                    f"No matching image for {first}. Expected {directory / second_name}."
                )
            yield ImagePair(first, second, subdir / first.name)
