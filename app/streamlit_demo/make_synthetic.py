"""Write synthetic PNG images to try the demo without any dataset or photo.

    python app/streamlit_demo/make_synthetic.py OUTPUT_FOLDER [disque|grille]

Brushed-metal discs (default) or wire grids, drawn locally. Folders: 1_reference (normal), 2_calibration (normal),
3_test (normal_*.png, and defaut_*.png with a scratch or a dark spot, a cut wire or a glue drop), 4_normales_cibles (normal, for step 5:
the page applies the lighting change itself). They say nothing about real parts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 320


def part(seed: int, defect: str | None = None, size: int = SIZE) -> Image.Image:
    """One disc; `defect` is None, 'rayure' (scratch) or 'tache' (spot)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size - 0.5
    x, y = x + rng.uniform(-0.01, 0.01), y + rng.uniform(-0.01, 0.01)
    radius = np.hypot(x, y)
    grain = np.asarray(Image.fromarray(np.uint8(rng.integers(0, 256, (size, size)))).filter(
        ImageFilter.BoxBlur(2)), dtype=float) - 127.5
    disc = 150 + 18 * np.cos(2 * np.pi * radius * 9) + 0.35 * grain + 25 * y + rng.uniform(-3, 3)
    grey = np.where(radius < 0.40, disc, 45 + 0.1 * grain)
    grey = np.where(radius < 0.09, 60 + 0.1 * grain, grey)
    if defect:
        angle, r = rng.uniform(0, 2 * np.pi), 0.24
        cx, cy = r * np.cos(angle), r * np.sin(angle)
        if defect == "rayure":
            t = rng.uniform(0, np.pi)
            along, across = (x - cx) * np.cos(t) + (y - cy) * np.sin(t), (y - cy) * np.cos(t) - (x - cx) * np.sin(t)
            grey = np.where((abs(along) < 0.10) & (abs(across) < 0.008), 245, grey)
        elif defect == "tache":
            grey = np.where(np.hypot(x - cx, (y - cy) * 1.4) < 0.045, 25, grey)
        else:
            raise ValueError(f"unknown defect {defect!r}")
    rgb = np.stack([grey, grey * 0.98, grey * 0.94], axis=-1)
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).filter(ImageFilter.GaussianBlur(0.6))


def grid(seed: int, defect: str | None = None, size: int = SIZE) -> Image.Image:
    """One wire grid, slightly rotated; `defect` is None, 'casse' (cut wire) or 'colle' (glue drop)."""
    if defect not in (None, "casse", "colle"):
        raise ValueError(f"unknown defect {defect!r}")
    rng = np.random.default_rng(seed)
    big = size + 140
    image = Image.new("RGB", (big, big), (70, 70, 72))
    draw = ImageDraw.Draw(image)
    pitch = 26 + rng.uniform(-0.4, 0.4)
    ox, oy = rng.uniform(0, pitch, 2)
    for i in range(-1, int(big / pitch) + 2):
        draw.line([(ox + i * pitch, 0), (ox + i * pitch, big)], fill=(165, 165, 168), width=7)
        draw.line([(0, oy + i * pitch), (big, oy + i * pitch)], fill=(185, 185, 188), width=7)
    cell = int(rng.integers(7, 10))
    x, y = ox + cell * pitch, oy + cell * pitch
    if defect == "casse":
        draw.rectangle([x - 5, y + 4, x + 5, y + pitch - 4], fill=(70, 70, 72))
    elif defect == "colle":
        draw.ellipse([x, y, x + 20, y + 16], fill=(150, 140, 110))
    image = image.rotate(rng.uniform(-4, 4), Image.BICUBIC).crop((70, 70, 70 + size, 70 + size))
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(0.8)), dtype=float) + rng.normal(0, 4, (size, size, 1))
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))


PIECES = {"disque": (part, ["rayure", "tache"]), "grille": (grid, ["casse", "colle"])}


def write(folder, n_reference: int = 30, n_calibration: int = 20, n_test: int = 4, n_target: int = 30,
          piece: str = "disque") -> dict:
    folder = Path(folder)
    draw, kinds = PIECES[piece]
    sets = {"1_reference": [(f"reference_{i:02d}", 1000 + i, None) for i in range(n_reference)],
            "2_calibration": [(f"calibration_{i:02d}", 2000 + i, None) for i in range(n_calibration)],
            "3_test": [(f"normal_{i:02d}", 3000 + i, None) for i in range(n_test)]
            + [(f"defaut_{kind}_{i:02d}", 4000 + i, kind) for i, kind in
               enumerate(kinds * ((n_test + 1) // 2))][:n_test],
            "4_normales_cibles": [(f"cible_{i:02d}", 5000 + i, None) for i in range(n_target)]}
    for name, images in sets.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        for stem, seed, defect in images:
            draw(seed, defect).save(folder / name / f"{stem}.png")
    return {name: len(images) for name, images in sets.items()}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in PIECES):
        sys.exit(__doc__)
    print(write(sys.argv[1], piece=sys.argv[2] if len(sys.argv) == 3 else "disque"))
