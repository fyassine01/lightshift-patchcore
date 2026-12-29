"""Compare lightshift.patchcore with the authors' reference code, stage by stage.

Needs a clone of amazon-science/patchcore-inspection and faiss-cpu
(requirements-reference.txt). It builds a tiny fake MVTec-style folder of
synthetic images, so no dataset is needed and no benchmark number is
produced: the output only says whether the two implementations agree.

    git clone https://github.com/amazon-science/patchcore-inspection <ref>
    git -C <ref> checkout fcaa92f124fb1ad74a7acf56726decd4b27cbcad
    python experiments/check_patchcore_reference.py --reference <ref> \
        --out results/patchcore_reference/check.json

Stages compared: image tensors (reference MVTecDataset vs our transform),
layer features, patch embeddings, coreset indices (same seed), memory bank,
patch scores, image scores and segmentation maps.
"""
import argparse
import copy
import json
import platform
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightshift import patchcore as ours  # noqa: E402


def make_fake_mvtec(root, n_train=6, n_test_good=2, n_test_bad=2, size=(340, 300), seed=7):
    """Synthetic textured images; 'bad' ones carry a bright square."""
    rng = np.random.default_rng(seed)
    cat = Path(root) / "fakecat"
    for sub in ("train/good", "test/good", "test/bad", "ground_truth/bad"):
        (cat / sub).mkdir(parents=True, exist_ok=True)

    def texture():
        base = rng.integers(60, 120, size=(size[1] // 10 + 1, size[0] // 10 + 1, 3), dtype=np.uint8)
        img = Image.fromarray(base).resize(size, Image.BILINEAR)
        noise = rng.integers(-12, 13, size=(size[1], size[0], 3))
        return np.clip(np.asarray(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)

    for i in range(n_train):
        Image.fromarray(texture()).save(cat / "train/good" / f"{i:03d}.png")
    for i in range(n_test_good):
        Image.fromarray(texture()).save(cat / "test/good" / f"{i:03d}.png")
    for i in range(n_test_bad):
        arr = texture()
        mask = np.zeros(arr.shape[:2], dtype=np.uint8)
        y, x = 80 + 30 * i, 100 + 20 * i
        arr[y:y + 40, x:x + 40] = 250
        mask[y:y + 40, x:x + 40] = 255
        Image.fromarray(arr).save(cat / "test/bad" / f"{i:03d}.png")
        Image.fromarray(mask).save(cat / "ground_truth/bad" / f"{i:03d}_mask.png")
    return Path(root), "fakecat"


def import_reference(path):
    sys.modules.setdefault("timm", types.ModuleType("timm"))  # backbones.py imports timm; unused here
    sys.path.insert(0, str(Path(path) / "src"))
    import patchcore.common  # noqa: F401
    import patchcore.datasets.mvtec as mvtec
    import patchcore.patchcore
    import patchcore.sampler
    import patchcore.utils
    return patchcore, mvtec


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def maxabs(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "max_abs": None}
    diff = np.abs(a - b)
    scale = np.abs(b).max() or 1.0
    return {"shape": list(a.shape), "max_abs": float(diff.max()), "max_rel_to_max": float(diff.max() / scale)}


def auroc(scores, labels):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def run(reference, percentage, pretrained, seed, workdir):
    pc, mvtec = import_reference(reference)
    config = ours.PatchCoreConfig(coreset_percentage=percentage, seed=seed)
    data_root, cat = make_fake_mvtec(workdir)
    train = mvtec.MVTecDataset(str(data_root), classname=cat, resize=256, imagesize=224,
                               split=mvtec.DatasetSplit.TRAIN)
    test = mvtec.MVTecDataset(str(data_root), classname=cat, resize=256, imagesize=224,
                              split=mvtec.DatasetSplit.TEST)
    out = {"percentage": percentage, "seed": seed, "pretrained_weights": pretrained,
           "train_images": len(train), "test_images": len(test)}

    transform = ours.image_transform(config)
    ref_train = torch.stack([train[i]["image"] for i in range(len(train))])
    ref_test = torch.stack([test[i]["image"] for i in range(len(test))])
    our_train = torch.stack([transform(Image.open(p[2]).convert("RGB")) for p in train.data_to_iterate])
    our_test = torch.stack([transform(Image.open(p[2]).convert("RGB")) for p in test.data_to_iterate])
    out["image_tensors"] = maxabs(our_train, ref_train) | {"test_max_abs": maxabs(our_test, ref_test)["max_abs"]}
    labels = [int(test[i]["is_anomaly"]) for i in range(len(test))]

    backbone = ours.load_backbone(config, pretrained=pretrained)
    ref_backbone = copy.deepcopy(backbone)
    ref_backbone.name, ref_backbone.seed = "wideresnet50", None
    device = torch.device("cpu")

    model = pc.patchcore.PatchCore(device)
    model.load(
        backbone=ref_backbone, layers_to_extract_from=list(config.layers), device=device,
        input_shape=(3, 224, 224), pretrain_embed_dimension=1024, target_embed_dimension=1024,
        patchsize=3, featuresampler=pc.sampler.ApproximateGreedyCoresetSampler(percentage, device),
        anomaly_scorer_num_nn=1, nn_method=pc.common.FaissNN(False, 4),
    )
    mine = ours.PatchCore(config, backbone=backbone, device="cpu")

    ref_maps = model.forward_modules["feature_aggregator"](ref_train)
    ref_maps = {k: v.clone() for k, v in ref_maps.items()}
    our_maps = mine.extractor(ref_train)
    out["layer_features"] = {k: maxabs(our_maps[k], ref_maps[k]) for k in config.layers}

    ref_emb = np.asarray(model._embed(ref_train))
    our_emb, grid = mine.embed(ref_train)
    out["patch_embeddings"] = maxabs(our_emb.numpy(), ref_emb) | {"grid": list(grid)}

    loader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=False)
    pc.utils.fix_seeds(seed, True, False)  # Python, NumPy and torch, as run_patchcore.py
    t0 = time.perf_counter()
    model.fit(loader)
    ref_fit_s = time.perf_counter() - t0
    ref_bank = model.anomaly_scorer.detection_features

    ref_rows = [int(np.flatnonzero((np.asarray(ref_emb) == row).all(1))[0]) for row in ref_bank]

    # Iterating a DataLoader draws its base seed from the global torch RNG,
    # before the projection is initialised. A plain list does not, so the
    # projection, and then the coreset, differ.
    ours.fix_seeds(seed)
    mine.fit([ref_train[i:i + 2] for i in range(0, len(ref_train), 2)])
    same_without_loader = ref_rows == mine.coreset_indices.tolist()

    ours.fix_seeds(seed)
    report = mine.fit(torch.utils.data.DataLoader(list(ref_train), batch_size=2, shuffle=False))
    our_bank = mine.bank.numpy()
    out["coreset"] = {
        "bank_size_reference": int(len(ref_bank)), "bank_size_ours": int(len(our_bank)),
        "same_indices_in_order": ref_rows == mine.coreset_indices.tolist(),
        "same_indices_without_dataloader": same_without_loader,
        "bank": maxabs(our_bank, ref_bank),
        "fit_seconds_reference": round(ref_fit_s, 3), "fit_seconds_ours": round(report.embed_seconds + report.coreset_seconds, 3),
    }

    ref_scores, ref_masks, _, _ = model.predict(torch.utils.data.DataLoader(test, batch_size=2, shuffle=False))
    our_scores, our_patch, our_seg = mine.predict(ref_test)
    out["image_scores"] = maxabs(our_scores, np.asarray(ref_scores))
    out["image_score_rank_equal"] = bool(np.array_equal(np.argsort(our_scores), np.argsort(np.asarray(ref_scores))))
    out["segmentation_maps"] = maxabs(np.stack(our_seg), np.stack(ref_masks))
    out["auroc_reference"] = auroc(np.asarray(ref_scores), labels)
    out["auroc_ours"] = auroc(our_scores, labels)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    import faiss
    import torchvision
    record = {
        "reference_commit": git_commit(args.reference),
        "expected_commit": ours.REFERENCE_COMMIT,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__,
                     "faiss": faiss.__version__},
        "data": "synthetic fake MVTec folder (no real dataset)",
        "runs": [],
    }
    for percentage in (0.01, 0.1):
        with tempfile.TemporaryDirectory() as tmp:
            record["runs"].append(run(args.reference, percentage, not args.random_weights, args.seed, tmp))
    text = json.dumps(record, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
