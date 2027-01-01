"""One pilot object end to end (docs/MILESTONE3_PILOT_PLAN.md §3-§11, §17).

The runner works on a dataset adapter:
* SyntheticDataset -- images generated in memory (Stage 3 tests, Stage 4 synthetic checks);
* VisADataset      -- refuses to open anything unless access.require_real_data_access passes for
                      the step (D16, D19, D21, R2). Never used before Stage 6.
MVTec AD and M2AD are refused (D2).

Order of work for one object (§9, D14): groups per seed; unshifted channel sums of every training
image; shifted channel sums of the union of the target pools; per seed, fix_seeds(s) then the bank
fit (s drives the split and the coreset) and the source threshold from the 20 source-calibration
scores (conformal, alpha = 0.10); test images embedded once per condition and scored against every
seed's bank; pixel metrics with the pilot masks (R3, R4).

Outputs: compact tables in `git_dir/<object>/` (manifest, scores, metrics, drift sufficient
statistics, drift table, run record, external manifest); bulky arrays in `external_dir/<object>/`.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightshift import patchcore as pc
from lightshift import shifts
from lightshift.conformal import conformal_threshold
from lightshift.metrics import au_pro, auroc, operating_point, pixel_auroc, ranking_calibration_losses
from lightshift.pilot import artifacts, features, groups as pg, masks as pm, resources
from lightshift.pilot import au_pro as ap
from lightshift.pilot import transforms as pt
from lightshift.pilot.access import require_pilot_dataset, require_real_data_access
from lightshift.runlog import run_record

ALPHA = 0.10
METRIC_FIELDS = ("object", "seed", "family", "level", "threshold", "auroc", "fpr", "recall", "ba_source",
                 "ba_reference_oracle", "ba_shifted_oracle", "ranking_loss", "calibration_loss", "ba_loss",
                 "au_pro_030", "au_pro_005", "pixel_auroc")
DRIFT_FIELDS = ("seed", "family", "level", "layer", "drift", "dropped_channels")


# ---------------------------------------------------------------- dataset adapters
class SyntheticDataset:
    """Deterministic synthetic objects: smooth textures; anomalies are bright blobs with a mask.

    objects: {name: {"train": n, "test_normal": n, "test_anomalous": n, "size": (w, h),
    "mask_encoding": "0/255" | "0/1", "greyscale": bool}}.
    """

    name = "synthetic"

    def __init__(self, objects: dict, seed: int = 0):
        self.objects = objects
        self.seed = seed

    def _spec(self, obj):
        return {"size": (300, 240), "mask_encoding": "0/255", "greyscale": False, **self.objects[obj]}

    def training_ids(self, obj):
        return [f"{obj}/train/good/{i:04d}.png" for i in range(self._spec(obj)["train"])]

    def test_records(self, obj):
        spec = self._spec(obj)
        normal = [(f"{obj}/test/good/{i:04d}.png", 0) for i in range(spec["test_normal"])]
        bad = [(f"{obj}/test/bad/{i:04d}.png", 1) for i in range(spec["test_anomalous"])]
        return normal + bad

    def _rng(self, image_id):
        return np.random.default_rng([self.seed, zlib.crc32(image_id.encode())])

    def _blob(self, image_id, w, h):
        rng = self._rng(image_id + "#blob")
        r = int(rng.integers(8, 20))
        cx, cy = int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4))
        yy, xx = np.mgrid[0:h, 0:w]
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r

    def load_image(self, obj, image_id):
        spec = self._spec(obj)
        w, h = spec["size"]
        rng = self._rng(image_id)
        base = rng.normal(0, 1, (h // 8 + 1, w // 8 + 1, 3))
        smooth = np.kron(base, np.ones((8, 8, 1)))[:h, :w]
        x = 110 + 25 * smooth + np.array([10.0, 0.0, -10.0])
        if "/bad/" in image_id:
            x[self._blob(image_id, w, h)] += 90
        x = np.clip(x, 0, 255).astype(np.uint8)
        if spec["greyscale"]:
            x[..., 1] = x[..., 0]
            x[..., 2] = x[..., 0]
        return Image.fromarray(x)

    def image_size(self, obj, image_id):
        return tuple(self._spec(obj)["size"])

    def load_mask(self, obj, image_id):
        if "/bad/" not in image_id:
            return None
        spec = self._spec(obj)
        w, h = spec["size"]
        value = 255 if spec["mask_encoding"] == "0/255" else 1
        return Image.fromarray((self._blob(image_id, w, h) * value).astype(np.uint8))


class VisADataset:
    """VisA through its split CSV. Construction itself checks the real-data authorization (R2)."""

    name = "visa"

    def __init__(self, root, step: str, split_csv: str = "split_csv/1cls.csv"):
        self.authorization = require_real_data_access(step)          # LIGHTSHIFT_M3_AUTH_DIR, fail closed
        self.root = Path(root)
        self.split_csv = self.root / split_csv
        self._splits = {}

    def _split(self, obj):
        if obj not in self._splits:
            self._splits[obj] = pg.read_visa_split(self.split_csv, obj)
        return self._splits[obj]

    def training_ids(self, obj):
        return list(self._split(obj)["train"])

    def test_records(self, obj):
        s = self._split(obj)
        return [(i, s["labels"][i]) for i in s["test"]]

    def load_image(self, obj, image_id):
        with Image.open(self.root / image_id) as image:
            return image.copy()

    def image_size(self, obj, image_id):
        """(width, height) from the file header only."""
        with Image.open(self.root / image_id) as image:
            return image.size

    def load_mask(self, obj, image_id):
        path = self._split(obj)["masks"].get(image_id)
        if path is None:
            return None
        with Image.open(self.root / path) as image:
            return image.copy()

    def mask_entries(self, obj):
        s = self._split(obj)
        return [(i, s["masks"][i]) for i in s["test"] if s["labels"][i]]


# ---------------------------------------------------------------- step 6a: mask-only checks
def mask_preflight(dataset, obj, mapping: pm.MulticlassMapping | None = None) -> dict:
    """Encoding inspection (R3) then crop check (D20, R4, V1) of one object's defective test masks."""
    require_pilot_dataset(dataset.name)
    defective = [i for i, label in dataset.test_records(obj) if label]
    inspections = [(i, pm.inspect_mask(dataset.load_mask(obj, i))) for i in defective]
    summary = pm.encoding_summary(inspections) if mapping is None else {"status": "PASS", "mapping": mapping.source}
    out = {"object": obj, "encoding": summary,
           "inspections": [{"image_id": i, **info} for i, info in inspections]}
    if summary["status"] != "PASS":
        out["status"] = "STOP"
        out["reason"] = "mask encoding cannot be interpreted safely (R3)"
        return out
    entries = [(i, pm.binarize_mask(dataset.load_mask(obj, i), mapping)[0]) for i in defective]
    out["crop_check"] = pm.crop_check(entries)
    out["status"] = out["crop_check"]["status"]
    return out


def dimension_summary(dataset, obj, image_ids) -> dict:
    """Actual image dimensions of an object (step 6b), for the Stage 6 resource gate."""
    sizes = [dataset.image_size(obj, i) for i in image_ids]
    pixels = [w * h for w, h in sizes]
    return {"images": len(sizes), "distinct_sizes": sorted({f"{w}x{h}" for w, h in sizes}),
            "max_width": max(w for w, _ in sizes), "max_height": max(h for _, h in sizes),
            "max_image_pixels": max(pixels)}


def greyscale_check(dataset, obj, image_ids) -> dict:
    """Share of greyscale images among `image_ids` (canonical images), for the temperature rule (§5)."""
    flags = [shifts.is_greyscale(pt.canonical_image(dataset.load_image(obj, i))) for i in image_ids]
    return {"images": len(flags), "greyscale": int(sum(flags)), "object_is_greyscale": bool(flags and all(flags)),
            "mixed": bool(any(flags) and not all(flags))}


# ---------------------------------------------------------------- backbone identity
def state_sha256(module) -> str:
    """SHA-256 of a module's parameters and buffers (names, dtypes, shapes, bytes), in name order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        x = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{x.dtype}|{tuple(x.shape)}|".encode())
        digest.update(x.numpy().tobytes() if x.dtype != torch.bfloat16 else x.float().numpy().tobytes())
    return digest.hexdigest()


def _check_backbone(dataset, backbone, backbone_id) -> dict:
    """Seed rule (Stage 3 review): one backbone for every seed; the run seed drives the split and the
    coreset only. Synthetic runs: a fixed shared backbone (random weights), identified by its state hash.
    Real runs: the frozen pretrained checkpoint, identical across seeds and objects, identified by the
    checkpoint file SHA-256 (patchcore.WEIGHTS_SHA256, checked by verify_weights) and the state hash."""
    state = state_sha256(backbone)
    if dataset.name == "synthetic":
        return {"kind": "fixed shared backbone (synthetic run)", "state_sha256": state,
                "checkpoint_sha256": (backbone_id or {}).get("checkpoint_sha256")}
    if not backbone_id or backbone_id.get("checkpoint_sha256") != pc.WEIGHTS_SHA256:
        raise ValueError("a real run needs the frozen pretrained checkpoint, identified by its SHA-256")
    if backbone_id.get("state_sha256") != state:
        raise ValueError("backbone state differs from the identified checkpoint")
    return {"kind": "frozen pretrained checkpoint", "state_sha256": state,
            "checkpoint_sha256": backbone_id["checkpoint_sha256"]}


# ---------------------------------------------------------------- helpers
def _batches(dataset, obj, ids, family, level, batch_size, config):
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        yield chunk, torch.stack([pt.pilot_tensor(dataset.load_image(obj, i), family, level, config) for i in chunk])


def score_against_banks(features_, grid, banks, num_nn: int = 1):
    """(image scores [B, S], patch grids [B, S, h, w]) of embedded images against each bank (as PatchCore.predict)."""
    b = len(features_) // (grid[0] * grid[1])
    image, patch = [], []
    for bank in banks:
        distances, _ = pc.squared_l2_nearest(features_, bank, num_nn)
        grid_scores = distances.mean(axis=-1).reshape(b, grid[0], grid[1])
        patch.append(grid_scores)
        image.append(grid_scores.reshape(b, -1).max(axis=-1))
    return np.stack(image, axis=1), np.stack(patch, axis=1)


def _stats_array(per_image, ids, layer):
    sums = np.stack([per_image[i][layer][0] for i in ids])
    squares = np.stack([per_image[i][layer][1] for i in ids])
    return sums, squares


# ---------------------------------------------------------------- one object
def run_object(dataset, obj: str, *, seeds, backbone, git_dir, external_dir, sizes=None, batch_size: int = 2,
               greyscale: bool = False, with_pixel: bool = True, config=pc.PatchCoreConfig(),
               expected_raw_shapes=features.WRN50_RAW_SHAPES, mapping=None, log=print, backbone_id=None) -> dict:
    """Run one object and write its outputs. Returns a summary (paths, timings, peaks)."""
    require_pilot_dataset(dataset.name)
    if dataset.name != "synthetic" and sizes is not None:
        raise ValueError("group sizes other than the protocol's are for synthetic data only (D10)")
    backbone_record = _check_backbone(dataset, backbone, backbone_id)     # before any image is listed
    seeds = [int(s) for s in seeds]
    started = time.perf_counter()
    git_obj, ext_obj = Path(git_dir) / obj, Path(external_dir) / obj
    conds = pt.conditions(greyscale=greyscale)
    train_ids = list(dataset.training_ids(obj))
    tests = list(dataset.test_records(obj))
    test_ids = [i for i, _ in tests]
    labels = {i: int(y) for i, y in tests}
    groups_by_seed = {s: pg.build_groups(train_ids, test_ids, s, sizes) for s in seeds}
    manifest = [row for s in seeds for row in pg.manifest_rows(obj, s, groups_by_seed[s], labels)]
    probe = pc.PatchCore(config, backbone=backbone)
    timings = {}

    # A. unshifted channel sums of every training image (bank: mu_s, sigma_s; pool: reference mu_t)
    t0 = time.perf_counter()
    train_stats = {}
    for chunk, x in _batches(dataset, obj, train_ids, "reference", 0, batch_size, config):
        f, grid, raw = features.embed_with_raw(probe, x)
        if expected_raw_shapes:
            features.check_raw_shapes(raw, expected_raw_shapes)
        for i, st in zip(chunk, features.image_channel_sums(f, grid, raw)):
            train_stats[i] = st
    timings["train_channel_sums_s"] = time.perf_counter() - t0

    # B. shifted channel sums of the union of the target pools
    t0 = time.perf_counter()
    pool_union = sorted(set().union(*(groups_by_seed[s]["target_pool"] for s in seeds)))
    pool_index = {i: n for n, i in enumerate(pool_union)}
    pool_stats = {c: {} for c in conds}
    pool_stats[conds[0]] = {i: train_stats[i] for i in pool_union}
    for cond in conds[1:]:
        for chunk, x in _batches(dataset, obj, pool_union, *cond, batch_size, config):
            f, grid, raw = features.embed_with_raw(probe, x)
            for i, st in zip(chunk, features.image_channel_sums(f, grid, raw)):
                pool_stats[cond][i] = st
    timings["pool_channel_sums_s"] = time.perf_counter() - t0

    # C. per seed: bank fit (seed drives split and coreset, D14) and source threshold
    t0 = time.perf_counter()
    banks, thresholds, cal_rows, fit_reports = [], [], [], {}
    for s in seeds:
        g = groups_by_seed[s]
        pc.fix_seeds(s)
        model = pc.PatchCore(dataclasses.replace(config, seed=s), backbone=backbone)
        report = model.fit(x for _, x in _batches(dataset, obj, g["bank"], "reference", 0, batch_size, config))
        fit_reports[s] = {"images": report.images, "patches": report.patches, "bank_size": report.bank_size,
                          "embed_seconds": report.embed_seconds, "coreset_seconds": report.coreset_seconds}
        cal_scores = []
        for chunk, x in _batches(dataset, obj, g["source_calibration"], "reference", 0, batch_size, config):
            scores_, _, _ = model.predict(x, with_maps=False)
            cal_scores += list(map(float, scores_))
            cal_rows += [{"object": obj, "seed": s, "group": "source_calibration", "image_id": i, "label": 0,
                          "family": "reference", "level": 0, "score": float(v)} for i, v in zip(chunk, scores_)]
        thresholds.append(conformal_threshold(cal_scores, ALPHA))
        banks.append(model.bank)
        del model
        if state_sha256(backbone) != backbone_record["state_sha256"]:
            raise RuntimeError(f"seed {s}: the backbone changed during the run (it must stay frozen)")
    timings["banks_s"] = time.perf_counter() - t0

    # D. test images: embedded once per condition, scored against every bank
    t0 = time.perf_counter()
    n, k_count, s_count = len(test_ids), len(conds), len(seeds)
    scores = np.zeros((n, k_count, s_count))
    grids = np.zeros((n, k_count, s_count, 28, 28), dtype=np.float32)
    for k, cond in enumerate(conds):
        row = 0
        for chunk, x in _batches(dataset, obj, test_ids, *cond, batch_size, config):
            f, grid = probe.embed(x)
            if tuple(grid) != (28, 28):
                raise ValueError(f"unexpected patch grid {grid}")
            img, patch = score_against_banks(f, grid, banks, config.num_nn)
            scores[row:row + len(chunk), k] = img
            grids[row:row + len(chunk), k] = patch
            row += len(chunk)
    timings["test_scoring_s"] = time.perf_counter() - t0

    # E. image and pixel metrics per (seed, condition)
    t0 = time.perf_counter()
    y = np.array([labels[i] for i in test_ids])
    eval_masks = None
    if with_pixel:
        eval_masks = [pm.evaluation_mask(dataset.load_mask(obj, i), config, mapping) for i in test_ids]
    metric_rows, au_pro_030, au_cells = [], np.full((k_count, s_count), np.nan), {}
    for k, (family, level) in enumerate(conds):
        for si, s in enumerate(seeds):
            op = operating_point(y, scores[:, k, si], thresholds[si])
            losses = ranking_calibration_losses(y, scores[:, 0, si], y, scores[:, k, si], thresholds[si])
            row = {"object": obj, "seed": s, "family": family, "level": level, "threshold": thresholds[si],
                   "auroc": auroc(y, scores[:, k, si]), "fpr": op["fpr"], "recall": op["recall"],
                   "ba_source": op["balanced_accuracy"], "ba_reference_oracle": losses["ba_reference_oracle"],
                   "ba_shifted_oracle": losses["ba_shifted_oracle"], "ranking_loss": losses["ranking_loss"],
                   "calibration_loss": losses["calibration_loss"],
                   "ba_loss": losses["ba_reference_oracle"] - losses["ba_shifted_source"]}
            if with_pixel and family not in shifts.MOVES_PIXELS:
                maps = pc.segmentation_maps(grids[:, k, si], config.imagesize, config.smoothing_sigma)
                row["au_pro_030"] = au_pro(eval_masks, maps, 0.30)
                row["au_pro_005"] = au_pro(eval_masks, maps, 0.05)
                row["pixel_auroc"] = pixel_auroc(eval_masks, maps)
                au_pro_030[k, si] = row["au_pro_030"]
                au_cells[(k, si)] = ap.image_counts(eval_masks, maps, ap.threshold_grid(eval_masks, maps))
            else:
                row.update(au_pro_030="NOT RUN", au_pro_005="NOT RUN", pixel_auroc="NOT RUN")
            metric_rows.append(row)
    timings["metrics_s"] = time.perf_counter() - t0

    # F. drift sufficient statistics (V2)
    per_seed = {}
    for s in seeds:
        g = groups_by_seed[s]
        source = {layer: features.aggregate([train_stats[i] for i in g["bank"]], layer) for layer in features.STAT_LAYERS}
        target = {c: {layer: features.aggregate([pool_stats[c][i] for i in g["target_pool"]], layer)
                      for layer in features.STAT_LAYERS} for c in conds}
        per_seed[s] = {"source": source, "target": target}
    drift_stats = features.drift_sufficient_statistics(per_seed, conds)

    # G. outputs: Git (compact) and outside Git (bulky), with the manifest of the latter
    external = artifacts.ExternalManifest()
    pool_arrays = {}
    for layer in features.STAT_LAYERS:
        sums = np.stack([np.stack([pool_stats[c][i][layer][0] for c in conds]) for i in pool_union])
        squares = np.stack([np.stack([pool_stats[c][i][layer][1] for c in conds]) for i in pool_union])
        pool_arrays[f"{layer}__sums"], pool_arrays[f"{layer}__squares"] = sums, squares
        positions = np.array([[pool_stats[c][i][layer][2] for c in conds] for i in pool_union], dtype=np.int64)
        if not (positions == positions[:, :1]).all():
            raise ValueError(f"{layer}: positions per image differ between conditions")
        pool_arrays[f"{layer}__positions"] = positions[:, 0]                 # spatial positions per image
    p = artifacts.write_external_npz(ext_obj / "pool_channel_sums.npz", external_dir,
                                     image_ids=np.array(pool_union),
                                     conditions=np.array([f"{f}:{lvl}" for f, lvl in conds]), **pool_arrays)
    external.add(p, "per-image, per-layer, per-channel sum, sum of squares and spatial-position count of the "
                    "target-pool union, every condition (D6 sufficient statistics; drift bootstrap, D4)")
    train_arrays = {}
    for layer in features.STAT_LAYERS:
        sums, squares = _stats_array(train_stats, train_ids, layer)
        train_arrays[f"{layer}__sums"], train_arrays[f"{layer}__squares"] = sums, squares
        train_arrays[f"{layer}__positions"] = np.array([train_stats[i][layer][2] for i in train_ids], dtype=np.int64)
    p = artifacts.write_external_npz(ext_obj / "train_channel_sums.npz", external_dir,
                                     image_ids=np.array(train_ids), **train_arrays)
    external.add(p, "per-image, per-layer, per-channel sum, sum of squares and spatial-position count of every "
                    "training image, unshifted (D6 sufficient statistics of mu_s, sigma_s)")
    p = artifacts.write_external_npz(ext_obj / "patch_grids.npz", external_dir, grids=grids,
                                     image_ids=np.array(test_ids), seeds=np.array(seeds),
                                     conditions=np.array([f"{f}:{lvl}" for f, lvl in conds]))
    external.add(p, "patch-score grids of the test images (AU-PRO maps and pixel AUROC)")
    if au_cells:
        stacked = ap.stack_counts(au_cells, n, conds, seeds)
        p = artifacts.write_external_npz(ext_obj / "au_pro_counts.npz", external_dir, image_ids=np.array(test_ids),
                                         seeds=np.array(seeds),
                                         conditions=np.array([f"{f}:{lvl}" for f, lvl in conds]), **stacked)
        external.add(p, "per-image AU-PRO counts at a fixed threshold grid, per condition and seed "
                        "(paired image bootstrap of AU-PRO at FPR 0.30, D4, D7)")

    score_rows = list(cal_rows)
    for i, image_id in enumerate(test_ids):
        for k, (family, level) in enumerate(conds):
            for si, s in enumerate(seeds):
                score_rows.append({"object": obj, "seed": s, "group": "test", "image_id": image_id,
                                   "label": labels[image_id], "family": family, "level": level,
                                   "score": float(scores[i, k, si])})
    written = {
        "manifest": artifacts.write_git_csv(git_obj / "manifest.csv", manifest,
                                            ("object", "seed", "group", "image_id", "scene_id", "label"), git_dir),
        "scores": artifacts.write_score_table(git_obj / "scores.csv", score_rows, git_dir),
        "metrics": artifacts.write_git_csv(git_obj / "metrics.csv", metric_rows, METRIC_FIELDS, git_dir),
        "drift_statistics": artifacts.write_drift_statistics(git_obj / "drift_statistics.npz", drift_stats, git_dir),
        "drift": artifacts.write_git_csv(git_obj / "drift.csv", features.drift_table(drift_stats), DRIFT_FIELDS, git_dir),
        "external_manifest": external.write(git_obj / "external_manifest.json", git_dir),
    }
    timings["total_s"] = time.perf_counter() - started
    forward_passes = (len(train_ids) + len(pool_union) * (len(conds) - 1) + len(test_ids) * len(conds)
                      + sum(len(groups_by_seed[s]["bank"]) + len(groups_by_seed[s]["source_calibration"]) for s in seeds))
    record = run_record(
        run_name=f"milestone3-pilot/{dataset.name}/{obj}", seed=seeds[0], config=config.to_dict(),
        groups={f"seed{s}/{g}": ids for s in seeds for g, ids in groups_by_seed[s].items()},
        extra={"dataset": dataset.name, "object": obj, "seeds": seeds, "alpha": ALPHA,
               "thresholds": dict(zip(map(str, seeds), thresholds)), "fit": {str(s): r for s, r in fit_reports.items()},
               "order": list(pt.ORDER), "order_version": pt.ORDER_VERSION,
               "conditions": [pt.describe_condition(*c) for c in conds], "greyscale": greyscale,
               "pool_union_images": len(pool_union), "forward_passes": forward_passes, "timings": timings, "process_peaks": resources.process_peaks(),
               "system_memory_after": resources.commit_status(), "drift_eps": features.DRIFT_EPS,
               "mask_pipeline": "R3 encoding check, nearest Resize(256), CenterCrop(224)" if with_pixel else "not used",
               "backbone": backbone_record,
               "au_pro_grid": {"step": ap.GRID_STEP, "max_fpr": ap.GRID_MAX_FPR} if au_cells else None,
               "external_bytes": sum(e["bytes"] for e in external.entries)})
    written["run_record"] = artifacts.write_git_json(git_obj / "run_record.json", record, git_dir)
    log(f"{obj}: done in {timings['total_s']:.1f} s")
    return {"written": {k: str(v) for k, v in written.items()}, "timings": timings,
            "forward_passes": forward_passes, "pool_union_images": len(pool_union),
            "process_peaks": record["extra"]["process_peaks"], "external_bytes": record["extra"]["external_bytes"]}


# ---------------------------------------------------------------- reload for the analysis
def load_object_results(git_dir, external_dir, obj: str, greyscale: bool | None = None):
    """ObjectResults from the Git tables (scores, drift statistics) and the external pool sums."""
    from lightshift.pilot.analysis import ObjectResults

    git_obj, ext_obj = Path(git_dir) / obj, Path(external_dir) / obj
    rows = artifacts.read_score_table(git_obj / "scores.csv")
    record = json.loads((git_obj / "run_record.json").read_text(encoding="utf-8"))
    seeds = record["extra"]["seeds"]
    conds = [(c["family"], c["level"]) for c in record["extra"]["conditions"]]
    test_ids = sorted({r["image_id"] for r in rows if r["group"] == "test"})
    index_t, index_k, index_s = ({v: i for i, v in enumerate(x)} for x in (test_ids, conds, seeds))
    scores = np.full((len(test_ids), len(conds), len(seeds)), np.nan)
    labels = np.zeros(len(test_ids), dtype=int)
    cal = {s: [] for s in seeds}
    for r in rows:
        if r["group"] == "source_calibration":
            cal[r["seed"]].append(r["score"])
            continue
        i = index_t[r["image_id"]]
        scores[i, index_k[(r["family"], r["level"])], index_s[r["seed"]]] = r["score"]
        labels[i] = r["label"]
    if np.isnan(scores).any():
        raise ValueError("score table incomplete")
    thresholds = np.array([conformal_threshold(cal[s], ALPHA) for s in seeds])
    stats = artifacts.read_drift_statistics(git_obj / "drift_statistics.npz")
    with (git_obj / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        man = list(csv.DictReader(stream))
    with np.load(ext_obj / "pool_channel_sums.npz", allow_pickle=False) as data:
        union = [str(x) for x in data["image_ids"]]
        pos = {i: n for n, i in enumerate(union)}
        sums = {layer: data[f"{layer}__sums"] for layer in features.STAT_LAYERS}
        positions = {layer: data[f"{layer}__positions"].astype(np.int64) for layer in features.STAT_LAYERS}
    members = [np.array([pos[r["image_id"]] for r in man if int(r["seed"]) == s and r["group"] == "target_pool"])
               for s in seeds]
    au = None
    metric_path = git_obj / "metrics.csv"
    with metric_path.open(newline="", encoding="utf-8") as stream:
        metric_rows = list(csv.DictReader(stream))
    if metric_rows and metric_rows[0]["au_pro_030"] not in ("", None, "NOT RUN"):   # row 0: the reference
        au = np.full((len(conds), len(seeds)), np.nan)
        for r in metric_rows:
            if r["au_pro_030"] != "NOT RUN":
                au[index_k[(r["family"], int(r["level"]))], index_s[int(r["seed"])]] = float(r["au_pro_030"])
    counts = None
    if (ext_obj / "au_pro_counts.npz").exists():
        with np.load(ext_obj / "au_pro_counts.npz", allow_pickle=False) as data:
            raw = {k: data[k] for k in data.files}
        order = [str(x) for x in raw["image_ids"]]
        if sorted(order) != test_ids:
            raise ValueError("AU-PRO counts do not cover the test images")
        old_to_new = np.array([index_t[i] for i in order])
        perm = np.argsort(old_to_new)                    # new row j <- old row perm[j]
        counts = {"thresholds": raw["thresholds"], "computed": raw["computed"],
                  "normal_total": raw["normal_total"][perm], "normal_ge": raw["normal_ge"][perm],
                  "region_image": old_to_new[raw["region_image"]], "region_area": raw["region_area"],
                  "region_ge": raw["region_ge"]}
    return ObjectResults(
        name=obj, conditions=conds, seeds=seeds, labels=labels, scores=scores, thresholds=thresholds,
        mu_s={layer: stats[f"{layer}/mu_s"] for layer in features.STAT_LAYERS},
        sigma_s={layer: stats[f"{layer}/sigma_s"] for layer in features.STAT_LAYERS},
        pool_sums=sums, pool_positions=positions, pool_members=members,
        greyscale=record["extra"]["greyscale"] if greyscale is None else greyscale, au_pro=au, test_ids=test_ids,
        au_pro_counts=counts)
