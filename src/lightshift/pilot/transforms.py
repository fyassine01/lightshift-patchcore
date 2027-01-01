"""Image pipeline of the pilot (docs/MILESTONE3_PILOT_PLAN.md §5, D18, R1).

Order: load -> RGB -> Resize(256) on the short side -> CenterCrop(224) -> shift -> ToTensor ->
Normalize (ImageNet). Every shift operator acts on the canonical 224 x 224 model input (R1), so:
* spatial parameters are in pixels of that image: the blur radius (1, 2, 3 px) and the perspective
  displacement (the right edge moves by 224 c / (1 + c) px);
* the other parameters keep their own units (brightness and contrast factors, gamma exponent,
  temperature gains, shade gains; the shade profile spans the 224-pixel width).
Protocol v2.2 has no noise family, and none is added.

With the reference condition the result is bit-identical to `lightshift.patchcore.image_transform`,
the Milestone 2 transform (tested). The gate path itself is not changed.
"""
from __future__ import annotations

from PIL import Image
from torchvision import transforms as T

from lightshift import patchcore as pc
from lightshift import shifts

ORDER = ("load", "RGB", "Resize(256, short side)", "CenterCrop(224)", "shift", "ToTensor", "Normalize(ImageNet)")
ORDER_VERSION = "m3-plan-r7/D18-R1"
REFERENCE = ("reference", 0)
TEST_FAMILIES = shifts.LIGHTING_FAMILIES          # QR1 / QR2 families
LIMIT_FAMILIES = shifts.LIMIT_FAMILIES            # reported separately
SPATIAL_UNITS = {
    "blur": "gaussian radius in pixels of the 224 x 224 model input",
    "perspective": "coefficient / 224-pixel width; right-edge displacement 224 c / (1 + c) px",
}


def canonical_image(image: Image.Image, config=pc.PatchCoreConfig()) -> Image.Image:
    """RGB, Resize(resize) on the short side, CenterCrop(imagesize): the model input before any shift."""
    rgb = image.convert("RGB")
    return T.CenterCrop(config.imagesize)(T.Resize(config.resize)(rgb))


def shifted_canonical(image: Image.Image, family: str, level: int, config=pc.PatchCoreConfig()) -> Image.Image:
    """The shifted 224 x 224 PIL image (R1: the shift comes after the crop)."""
    return shifts.apply_shift(canonical_image(image, config), family, level)


_TO_TENSOR = T.ToTensor()
_NORMALIZE = T.Normalize(mean=pc.IMAGENET_MEAN, std=pc.IMAGENET_STD)


def pilot_tensor(image: Image.Image, family: str, level: int, config=pc.PatchCoreConfig()):
    """Normalised [3, 224, 224] tensor of `image` under (family, level)."""
    return _NORMALIZE(_TO_TENSOR(shifted_canonical(image, family, level, config)))


def perspective_edge_displacement_px(level: int, width: int = 224) -> float:
    """Horizontal displacement of the right edge for `apply_shift(..., "perspective", level)` at `width`.

    apply_shift samples the input at x / (1 + c x / W), so the output pixel at x = W reads W / (1 + c).
    """
    c = shifts.PARAMETERS["perspective"][level]["coefficient"]
    return width * c / (1 + c)


def conditions(greyscale: bool = False, include_limit: bool = True) -> list[tuple[str, int]]:
    """Reference first, then the test families (temperature dropped on greyscale objects), then the limit families."""
    families = tuple(f for f in TEST_FAMILIES if not (greyscale and f in shifts.COLOUR_ONLY))
    if include_limit:
        families += LIMIT_FAMILIES
    return shifts.conditions(families, shifts.LEVELS, include_reference=True)


def describe_condition(family: str, level: int) -> dict:
    """Parameters and units logged with every output row (§5)."""
    out = dict(shifts.describe(family, level), order_version=ORDER_VERSION)
    if family in SPATIAL_UNITS and level:
        out["units"] = SPATIAL_UNITS[family]
        if family == "perspective":
            out["right_edge_displacement_px"] = round(perspective_edge_displacement_px(level), 4)
    return out
