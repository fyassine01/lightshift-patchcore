"""Frozen Wide ResNet features and deterministic photometric test conditions."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor

FAMILIES = ("brightness", "gamma", "contrast", "temperature", "shade")


def shift(image, family, level):
    if level == 0:
        return image
    if family == "brightness":
        return ImageEnhance.Brightness(image).enhance(1 - 0.2 * level)
    if family == "contrast":
        return ImageEnhance.Contrast(image).enhance(1 - 0.2 * level)
    if family == "blur":
        return image.filter(ImageFilter.GaussianBlur(level))
    if family == "perspective":
        return image.transform(
            image.size,
            Image.Transform.PERSPECTIVE,
            (1, 0, 0, 0, 1, 0, 0.18 * level / image.width, 0),
            resample=Image.Resampling.BILINEAR,
        )
    x = np.asarray(image).astype(np.float32) / 255
    if family == "gamma":
        x = x ** (1 + 0.35 * level)
    elif family == "temperature":
        x *= np.array([1 + 0.09 * level, 1.0, 1 - 0.14 * level], dtype=np.float32)
    elif family == "shade":
        x *= np.linspace(1 - 0.23 * level, 1, image.width)[None, :, None]
    else:
        raise ValueError(family)
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


class Encoder:
    def __init__(self):
        w = Wide_ResNet50_2_Weights.IMAGENET1K_V1
        self.net = create_feature_extractor(
            wide_resnet50_2(weights=w),
            return_nodes={"layer2": "mid", "layer3": "deep"},
        ).eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), antialias=True),
                transforms.ToTensor(),
                transforms.Normalize(w.transforms().mean, w.transforms().std),
            ]
        )

    @torch.inference_mode()
    def full(self, images):
        maps = self.net(torch.stack([self.transform(i) for i in images]))
        mid = F.avg_pool2d(maps["mid"], 3, 1, 1)
        deep = F.interpolate(
            F.avg_pool2d(maps["deep"], 3, 1, 1),
            size=mid.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return torch.cat([mid, deep], 1)

    def compact(self, images):
        rng = np.random.default_rng(42)
        channels = np.r_[rng.choice(512, 48, replace=False), 512 + rng.choice(1024, 48, replace=False)]
        return F.adaptive_avg_pool2d(self.full(images)[:, channels], (8, 8)).flatten(2).transpose(1, 2).numpy()


def make_extractor(device):
    weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
    model = (
        create_feature_extractor(
            wide_resnet50_2(weights=weights),
            return_nodes={"layer2": "mid", "layer3": "deep"},
        )
        .eval()
        .to(device)
    )
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )

    @torch.inference_mode()
    def extract(path, factor=1.0):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if factor != 1:
                image = ImageEnhance.Brightness(image).enhance(factor)
            features = model(transform(image).unsqueeze(0).to(device))
        mid = F.avg_pool2d(features["mid"], 3, 1, 1)
        deep = F.avg_pool2d(features["deep"], 3, 1, 1)
        deep = F.interpolate(deep, size=mid.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([mid, deep], dim=1)[0].flatten(1).T.contiguous()

    return extract
