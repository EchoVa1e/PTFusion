from PIL import Image
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_image(image):
    return TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)


def denormalize_image(tensor):
    tensor = tensor.float()
    mean = tensor.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = tensor.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return ((tensor * std + mean) * 255).clamp(0, 255) / 255


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def restore_visible_chroma(fused, visible):
    luminance = fused.convert("YCbCr").getchannel("Y")
    _, cb, cr = visible.convert("YCbCr").split()
    return Image.merge("YCbCr", (luminance, cb, cr)).convert("RGB")
