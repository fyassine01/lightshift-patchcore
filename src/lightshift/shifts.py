"""Controlled, deterministic photometric shifts (docs/chunk04.md, docs/chunk05.md, docs/chunk07.md).

The same generator serves two purposes that must never share a family:
* building B1 banks (augmentation), and
* creating shifted test conditions.
`check_unseen()` enforces this rule (docs/chunk05.md, "leave one family out").

Photometric shifts never move pixels, so defect masks stay valid. `blur` and `perspective`
are kept only as limit cases (QR6); `perspective` moves pixels and invalidates the masks.
Parameter values are those of the v1 study (src/lightshift/imaging.py, commit 733f2c4),
so archived results stay reproducible. Level 0 is the identity.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

LIGHTING_FAMILIES = ("brightness", "gamma", "contrast", "temperature", "shade")
LIMIT_FAMILIES = ("blur", "perspective")
LEVELS = (1, 2, 3)

# Exact parameter of each family at each severity level (published in docs/PROTOCOL.md).
# The expressions are those of the v1 code, unrounded, so that pixels are bit-identical.
PARAMETERS = {
    "brightness": {lvl: {"factor": 1 - 0.2 * lvl} for lvl in LEVELS},
    "contrast": {lvl: {"factor": 1 - 0.2 * lvl} for lvl in LEVELS},
    "gamma": {lvl: {"exponent": 1 + 0.35 * lvl} for lvl in LEVELS},
    "temperature": {lvl: {"gain_r": 1 + 0.09 * lvl, "gain_g": 1.0, "gain_b": 1 - 0.14 * lvl} for lvl in LEVELS},
    "shade": {lvl: {"left_gain": 1 - 0.23 * lvl, "right_gain": 1.0} for lvl in LEVELS},
    "blur": {lvl: {"gaussian_radius_px": float(lvl)} for lvl in LEVELS},
    "perspective": {lvl: {"coefficient": 0.18 * lvl} for lvl in LEVELS},
}
COLOUR_ONLY = frozenset({"temperature"})
MOVES_PIXELS = frozenset({"perspective"})


class ShiftLeakError(ValueError):
    """Raised when a B1 bank would be tested on a family it contains."""


def describe(family: str, level: int) -> dict:
    """Parameters to log with every shifted image."""
    if level == 0:
        return {"family": family, "level": 0}
    return {"family": family, "level": level, **{k: round(v, 6) for k, v in _parameters(family, level).items()}}


def _parameters(family: str, level: int) -> dict:
    try:
        return PARAMETERS[family][level]
    except KeyError as error:
        raise ValueError(f"unknown family/level {family!r}/{level!r}") from error


def is_greyscale(image: Image.Image) -> bool:
    """True for single-channel images and RGB images whose three channels are identical."""
    if image.mode in ("L", "LA", "I", "I;16", "F", "1"):
        return True
    x = np.asarray(image.convert("RGB"))
    return bool((x[..., 0] == x[..., 1]).all() and (x[..., 1] == x[..., 2]).all())


def apply_shift(image: Image.Image, family: str, level: int, *, allow_greyscale_colour: bool = False) -> Image.Image:
    """Return a shifted RGB copy of `image`. Deterministic: no random number is used."""
    if level == 0:
        if family not in PARAMETERS and family != "reference":
            raise ValueError(f"unknown family {family!r}")
        return image.convert("RGB")
    params = _parameters(family, level)
    if family in COLOUR_ONLY and not allow_greyscale_colour and is_greyscale(image):
        raise ValueError(f"{family!r} has no physical meaning on a greyscale image (docs/chunk04.md)")
    rgb = image.convert("RGB")
    if family == "brightness":
        return ImageEnhance.Brightness(rgb).enhance(params["factor"])
    if family == "contrast":
        return ImageEnhance.Contrast(rgb).enhance(params["factor"])
    if family == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(params["gaussian_radius_px"]))
    if family == "perspective":
        return rgb.transform(
            rgb.size,
            Image.Transform.PERSPECTIVE,
            (1, 0, 0, 0, 1, 0, params["coefficient"] / rgb.width, 0),
            resample=Image.Resampling.BILINEAR,
        )
    x = np.asarray(rgb).astype(np.float32) / 255
    if family == "gamma":
        x = x ** params["exponent"]
    elif family == "temperature":
        x *= np.array([params["gain_r"], params["gain_g"], params["gain_b"]], dtype=np.float32)
    elif family == "shade":
        # In place, so the result stays float32 exactly as in v1.
        x *= np.linspace(params["left_gain"], params["right_gain"], rgb.width)[None, :, None]
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def conditions(families=LIGHTING_FAMILIES, levels=LEVELS, include_reference: bool = True):
    """List of (family, level) test conditions, the reference first."""
    out = [("reference", 0)] if include_reference else []
    return out + [(f, lvl) for f in families for lvl in levels]


def leave_one_family_out(test_family: str, families=LIGHTING_FAMILIES) -> tuple[str, ...]:
    """Families allowed in a B1 bank that will be tested on `test_family`."""
    if test_family not in families:
        raise ValueError(f"unknown family {test_family!r}")
    return tuple(f for f in families if f != test_family)


def check_unseen(bank_families, test_family: str) -> None:
    """Refuse to evaluate a B1 bank on a family it was augmented with."""
    if test_family in set(bank_families):
        raise ShiftLeakError(f"B1 bank contains {test_family!r}: testing on it measures memory, not robustness")
