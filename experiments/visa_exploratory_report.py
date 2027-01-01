"""Tables and figures of experiments/visa_exploratory.py (exploratory, real VisA images).

    python experiments/visa_exploratory_report.py [--pixel OBJECT]     # --pixel: AU-PRO of one object, cached

Recall is always shown with the false-positive rate (FPR): a low FPR alone can hide missed defects.
Uncertainty: paired bootstrap over TEST IMAGES inside each object (an image keeps all its conditions together),
objects fixed. The 15 conditions reuse the same images, so they are never counted as 15 independent results.
Not covered by the interval: another split, another calibration pool, other objects.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import visa_exploratory as ve                                                   # noqa: E402

from lightshift import metrics, patchcore as pc, shifts                         # noqa: E402

RESULTS = ROOT / "results" / "visa_exploratoire"
METHODS = ("PatchCore", "B3", "B1", "B1+B3", "b2a+B3", "b2a_cap2+B3", "b2c+B3", "B2b", "B2b+B3", "B1+B2b", "B1+B2b+B3")
NAMES = {"b2a+B3": "B2a+B3", "b2a_cap2+B3": "B2a bornée ×2 + B3", "b2c+B3": "B2c+B3"}
SHIFTED = [(f, lvl) for f in shifts.LIGHTING_FAMILIES for lvl in shifts.LEVELS]
LIMITS = [(f, ve.LIMIT_LEVEL) for f in shifts.LIMIT_FAMILIES]
PIXEL_METHODS = ("PatchCore", "b2a", "b2a_cap2", "B1", "B2b", "B1+B2b")
PIXEL_CONDITIONS = [("reference", 0)] + [(f, 3) for f in shifts.LIGHTING_FAMILIES]


def split_name(method: str) -> tuple[str, str]:
    """(key of the scores, key of the thresholds) of a method."""
    if method == "B3":
        return "PatchCore", "PatchCore+B3"
    return method.removesuffix("+B3"), method


def alarms(cell, method: str) -> tuple[np.ndarray, np.ndarray]:
    """(alarm probability of each test image over the calibration draws, F1 of each draw)."""
    key, rows = split_name(method)
    scores, limits = np.atleast_2d(cell[f"scores|{key}"]), cell[f"draws|{rows}"][:, 0]
    per = len(limits) // len(scores)
    flags = np.concatenate([s[None] > limits[i * per:(i + 1) * per, None] for i, s in enumerate(scores)])
    y = cell["labels"] == 1
    tp, fp = flags[:, y].sum(1), flags[:, ~y].sum(1)
    return flags.mean(0), 2 * tp / (tp + fp + y.sum())


def load(seed: int = 0) -> dict:
    """{object: {(family, level): arrays}} for the objects whose 18 conditions are complete."""
    out = {}
    for obj in ve.OBJECTS:
        folder = ve.OUT / f"{obj}_s{seed}"
        cells = {c: folder / f"{c[0]}_{c[1]}.npz" for c in [("reference", 0)] + SHIFTED + LIMITS}
        if all(p.exists() for p in cells.values()):
            out[obj] = {}
            for c, p in cells.items():
                with np.load(p) as data:
                    out[obj][c] = {k: data[k] for k in data.files if not k.startswith("maps|")}
    return out


def auroc(cell, method: str) -> float:
    key, _ = split_name(method)
    return float(np.mean([metrics.auroc(cell["labels"], s) for s in np.atleast_2d(cell[f"scores|{key}"])]))


def point(cells: dict, method: str, conditions) -> dict:
    rows = []
    for c in conditions:
        q, f1 = alarms(cells[c], method)
        y = cells[c]["labels"] == 1
        rows.append((auroc(cells[c], method), q[y].mean(), q[~y].mean(), f1.mean()))
    a, recall, fpr, f1 = np.mean(rows, axis=0)
    return {"auroc": a, "recall": recall, "fpr": fpr, "balanced": (recall + 1 - fpr) / 2, "f1": f1}


def per_image(cells, method, conditions):
    """Alarm probability of each test image, averaged over the conditions."""
    return np.mean([alarms(cells[c], method)[0] for c in conditions], axis=0)


def paired_intervals(data, method, control, conditions, n_boot: int = 10_000, seed: int = 0) -> dict:
    """95 % intervals of recall and FPR differences (method - control), mean over objects."""
    rng, recall, fpr = np.random.default_rng(seed), [], []
    for cells in data.values():
        y = cells[("reference", 0)]["labels"] == 1
        d = per_image(cells, method, conditions) - per_image(cells, control, conditions)
        for values, out in ((d[y], recall), (d[~y], fpr)):
            out.append(values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1))
    out = {}
    for name, draws in (("recall", recall), ("fpr", fpr)):
        out[name] = tuple(np.percentile(np.mean(draws, axis=0), [2.5, 97.5]))
    return out


def questions(data) -> dict:
    """QR1 (drift against loss) and QR2 (ranking loss against threshold loss), vanilla PatchCore."""
    qr1, qr2 = {}, {}
    for obj, cells in data.items():
        ref = cells[("reference", 0)]
        limit, y = float(ref["draws|PatchCore"][0, 0]), ref["labels"]
        base = auroc(ref, "PatchCore")
        drift = np.array([cells[c]["drift"] for c in SHIFTED])
        drop = [base - auroc(cells[c], "PatchCore") for c in SHIFTED]
        rise = [cells[c]["draws|PatchCore"][0, 1] - ref["draws|PatchCore"][0, 1] for c in SHIFTED]
        losses = [metrics.ranking_calibration_losses(y, ref["scores|PatchCore"], y, cells[c]["scores|PatchCore"], limit)
                  for c in SHIFTED]
        qr1[obj] = {"layer2_auroc": spearmanr(drift[:, 0], drop)[0], "layer3_auroc": spearmanr(drift[:, 1], drop)[0],
                    "layer2_fpr": spearmanr(drift[:, 0], rise)[0], "layer3_fpr": spearmanr(drift[:, 1], rise)[0]}
        qr2[obj] = {k: float(np.mean([v[k] for v in losses])) for k in ("ranking_loss", "calibration_loss")}
    return {"qr1": qr1, "qr2": qr2}


def evaluation_mask(name):
    """224 x 224 defect mask: any non-zero VisA value is a defect (nearest resize, centred crop)."""
    from PIL import Image

    from lightshift.pilot.masks import pilot_mask_pipeline
    if name is None:
        return np.zeros((224, 224), bool)
    values = np.asarray(Image.open(ve.DATA / name))
    return pilot_mask_pipeline((values if values.ndim == 2 else values.max(-1) > 0).astype(bool).astype(np.uint8))[1].astype(bool)


def pixel(obj: str, seed: int = 0) -> None:
    folder = ve.OUT / f"{obj}_s{seed}"
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    masks = [evaluation_mask(record["masks"][i]) for i in record["groups"]["test"]]
    defects = sum(record["masks"][i] is not None for i in record["groups"]["test"])
    out = {"masks_outside_the_crop": defects - sum(m.any() for m in masks), "defects": defects, "rows": []}
    for family, level in PIXEL_CONDITIONS:
        with np.load(folder / f"{family}_{level}.npz") as data:
            for method in PIXEL_METHODS:
                maps = pc.segmentation_maps(data[f"maps|{method}"].reshape(-1, 28, 28))
                out["rows"].append({"condition": f"{family}-{level}", "method": method,
                                    "au_pro_030": metrics.au_pro(masks, maps, 0.30)})
    (folder / "pixel.json").write_text(json.dumps(out, indent=1, default=int), encoding="utf-8")
    print(f"{obj}: {out['masks_outside_the_crop']} defect(s) of {defects} outside the crop")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def figures(shifted, family_rows, objects) -> None:
    """Two static charts; every value is also in the CSV files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "text.color": "#191919", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#191919", "axes.spines.top": False, "axes.spines.right": False})
    note = f"Exploratoire, VisA ({', '.join(objects)}), éclairages simulés, 1 graine"
    rows = shifted[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "fpr", "Fausses alarmes (plus bas = mieux)"), (axes[1], "recall", "Défauts trouvés (plus haut = mieux)")):
        values = [100 * row[key] for row in rows]
        ax.barh([row["methode"] for row in rows], values, height=0.6, color="#257de0")
        for i, v in enumerate(values):
            ax.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=9, bbox={"fc": "white", "ec": "none", "pad": 1}, zorder=3)
        ax.set(xlim=(0, 112), xticks=range(0, 101, 25), title=title)
        ax.tick_params(length=0)
    axes[0].axvline(10, color="#666666", lw=1, ls="--")
    axes[0].text(11, len(rows) - 0.35, "cible 10 %", fontsize=8, color="#666666")
    fig.text(0.01, 0.01, f"Moyenne sur 15 éclairages. {note}.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "methodes.png", dpi=160)
    plt.close(fig)

    titles = {"brightness": "Luminosité", "gamma": "Gamma", "contrast": "Contraste", "temperature": "Température", "shade": "Ombre"}
    series = (("PatchCore", "#257de0", "o"), ("B3", "#f47230", "s"), ("B2a bornée ×2 + B3", "#00b894", "^"))
    fig, axes = plt.subplots(2, 5, figsize=(11, 5), sharex=True, sharey=True)
    for j, (family, title) in enumerate(titles.items()):
        for i, (key, label) in enumerate((("fpr", "Fausses alarmes (%)"), ("recall", "Défauts trouvés (%)"))):
            ax = axes[i, j]
            for name, colour, marker in series:
                ax.plot(shifts.LEVELS, [100 * r[key] for r in family_rows if r["famille"] == family and r["methode"] == name],
                        color=colour, marker=marker, lw=2, ms=7, mec="white", label=name)
            ax.grid(axis="y", color="#eeeeee")
            ax.set(ylim=(0, 105), xticks=shifts.LEVELS)
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("niveau")
            if j == 0:
                ax.set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(0.01, 0.01, note + ".", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(RESULTS / "familles.png", dpi=160)
    plt.close(fig)


def main():
    data = load()
    if not data:
        raise SystemExit("no complete object yet")
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary, detail, family_rows = [], [], []
    groups = {"reference": [("reference", 0)], "15 décalages": SHIFTED, "flou": LIMITS[:1], "perspective": LIMITS[1:]}
    for method in METHODS:
        for group, conditions in groups.items():
            if method == "b2c+B3" and group in ("flou", "perspective"):
                continue
            points = {o: point(cells, method, conditions) for o, cells in data.items()}
            row = {"methode": NAMES.get(method, method), "conditions": group,
                   **{k: float(np.mean([p[k] for p in points.values()])) for k in ("auroc", "recall", "fpr", "balanced", "f1")}}
            if group == "15 décalages":
                for control in ("PatchCore", "B3"):
                    ci = paired_intervals(data, method, control, conditions)
                    row |= {f"{m}_moins_{control}_{b}": float(v) for m in ("recall", "fpr")
                            for b, v in zip(("bas", "haut"), ci[m])}
                detail += [{"objet": o, "methode": row["methode"], **p} for o, p in points.items()]
                family_rows += [{"famille": f, "niveau": lvl, "methode": row["methode"],
                                 **{k: float(np.mean([point(c, method, [(f, lvl)])[k] for c in data.values()]))
                                    for k in ("auroc", "recall", "fpr", "balanced")}} for f, lvl in SHIFTED]
            summary.append(row)
    shifted = [r for r in summary if r["conditions"] == "15 décalages"]
    write_csv(RESULTS / "decalages.csv", shifted)
    write_csv(RESULTS / "autres_conditions.csv", [r for r in summary if r["conditions"] != "15 décalages"])
    write_csv(RESULTS / "par_objet.csv", detail)
    write_csv(RESULTS / "par_famille.csv", family_rows)
    runs = {o: json.loads((ve.OUT / f"{o}_s0" / "run.json").read_text(encoding="utf-8")) for o in data}
    extra = {"status": "EXPLORATORY", "objects": list(data), **questions(data),
             "wrn50_ms_per_image": {o: r["embed_ms_per_image"] for o, r in runs.items()}}
    pixels = {o: json.loads(p.read_text(encoding="utf-8")) for o in data if (p := ve.OUT / f"{o}_s0" / "pixel.json").exists()}
    if pixels:
        rows = [dict(r, object=o) for o, p in pixels.items() for r in p["rows"]]
        extra["masks_outside_the_crop"] = {o: [p["masks_outside_the_crop"], p["defects"]] for o, p in pixels.items()}
        extra["au_pro_030"] = {m: {g: float(np.mean([r["au_pro_030"] for r in rows if r["method"] == m
                                                     and (r["condition"] == "reference-0") == (g == "reference")]))
                                   for g in ("reference", "level 3")} for m in PIXEL_METHODS}
    (RESULTS / "questions.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    figures(shifted, family_rows, list(data))
    print("objets:", ", ".join(data))
    for r in summary:
        print(f"{r['conditions']:13} {r['methode']:22} AUROC {r['auroc']:.3f} rappel {r['recall']:.3f} "
              f"FPR {r['fpr']:.3f} equilibree {r['balanced']:.3f} F1 {r['f1']:.3f}")
    print(json.dumps({k: extra[k] for k in ("qr1", "qr2")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixel", choices=ve.OBJECTS)
    args = parser.parse_args()
    pixel(args.pixel) if args.pixel else main()
