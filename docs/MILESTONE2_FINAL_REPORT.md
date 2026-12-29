# Milestone 2: final report (PatchCore reproduction gate)

29 December 2026, branch `milestone-2-prep`. The gate ran at commit `9a32bee`, with a clean working tree.

**Frozen gate verdict: PASS.** Each category is within ± 2 points and the mean is within ± 1 point (`configs/reproduction.toml`, chunk 08).
**Project subject (GO/NO-GO 1, "± 1 point", per category): not met for screw** (−1.09). Pill and capsule are within ± 1. Both readings are given below. The targets, the seed and the configuration were not changed before or after the run.

**Review, 29 December 2026:** the frozen gate is accepted as PASS. The ± 1 discrepancy for screw stays documented and open for the teacher; milestone 3 waits for that review. Handover: [MILESTONE2_HANDOVER.md](MILESTONE2_HANDOVER.md).

Milestone 2 was proposed for review on the frozen criterion. The reviewer decides whether the ± 1 reading of the subject also applies; see §6.

## 1. Dataset

| Item | Value |
|---|---|
| Source | official MVTec AD download page; licence CC BY-NC-SA 4.0 accepted by a team member personally |
| Archive | `mvtec_anomaly_detection.tar.xz`, 5,264,982,680 bytes, SHA-256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` (MVTec publishes no checksum, so this is a record, not a comparison) |
| Integrity | full `xz` decompression and `tar` listing before extraction: no error; 6,880 entries, no absolute path, no `..`, no link |
| Location | `C:\datasets\LightShift-PatchCore\MVTec-AD`, the 15 categories directly inside it; outside Git |
| Files | 6,644 on disk = 6,644 in the archive (6,612 PNG, 32 readme/licence text files) |
| Verifier | `verify_datasets.py mvtec_ad`: **FULL_PASS**. 15/15 categories valid; 5,354 images, 1,725 in the test set (equal to the paper); no missing or extra mask; no problem. [mvtec_ad_check.json](../results/datasets/mvtec_ad_check.json), committed in `9a32bee` |
| Decoding | the verifier does not open images, so a separate one-off check decoded all 6,612 PNGs with Pillow: 0 failures |

| Gate category | train/good | test/good | test defective (types) | masks | image size |
|---|---:|---:|---:|---:|---|
| screw | 320 | 41 | 119 (5) | 119 | 1024 × 1024, greyscale |
| pill | 267 | 26 | 141 (7) | 141 | 800 × 800, RGB |
| capsule | 219 | 23 | 109 (5) | 109 | 1000 × 1000, RGB |

## 2. Configuration that ran

Read from `configs/reproduction.toml` and stored in every `record.json` (config SHA-256 `b1db57840bd96a14…`, the same for the three categories). Nothing was passed on the command line.

| Item | Value |
|---|---|
| Implementation | `lightshift.patchcore`, reconciled with the authors' code (amazon-science/patchcore-inspection, commit `fcaa92f`). The earlier equivalence check found identical features, bank and coreset indices, and scores within 5e-7 ([check.json](../results/patchcore_reference/check.json)) |
| Backbone | torchvision `wide_resnet50_2`, `IMAGENET1K_V1`; SHA-256 `95faca4d…50b8` checked before the run |
| Features | layer2 + layer3, patch size 3, stride 1, 1024-dim pre-projection and target embedding |
| Pre-processing | resize 256, centre crop 224, ImageNet normalisation, no augmentation |
| Coreset | approximate greedy, 1 % (`coreset_percentage = 0.01`), 10 starting points, projection to 128 dims |
| Scoring | k = 1 nearest neighbour; image score = max patch score, no re-weighting (as in the authors' code); Gaussian smoothing σ = 4 for the maps |
| Seed | 0 |
| Hardware | AMD Ryzen 5 PRO 5650U, 6 cores / 12 threads, 14.8 GB RAM, no GPU; torch uses 12 threads |
| Software | Windows 11 (10.0.26200), Python 3.12.10, torch 2.15.0+cpu, torchvision 0.29.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, Pillow 13.0.0 |

## 3. Results against the published targets

Image AUROC (%), our `metrics.auroc`. Recomputed independently from the raw `scores.csv` with `sklearn.metrics.roc_auc_score`: the same to 4 decimals for all three.

| Category | Target (Table S1) | Measured | Gap | Frozen gate (± 2) | Subject (± 1) |
|---|---:|---:|---:|---|---|
| screw | 96.4 | 95.3064 | −1.0936 | PASS | **outside** (by 0.09) |
| pill | 97.0 | 97.4086 | +0.4086 | PASS | within |
| capsule | 98.0 | 97.6865 | −0.3135 | PASS | within |
| **mean** | 97.1333 | 96.8005 | −0.3328 | PASS (± 1) | — |

- **Frozen gate: PASS.** All three categories are within ± 2 and the mean is within ± 1 (`gate.json`, `verdict.status = "PASS"`).
- **Subject ± 1 per category: FAIL.** Screw is 1.09 points below its target; pill and capsule pass.

Secondary metrics (recorded, not part of the gate). Pixel AUROC and AU-PRO up to FPR 0.30 are computed on all test images.

| Category | Pixel AUROC, ours | Paper (S2) | AU-PRO@0.30, ours | Paper (S3) |
|---|---:|---:|---:|---:|
| screw | 99.27 | 99.2 | 95.21 | 97.1 |
| pill | 97.43 | 97.1 | 94.11 | 92.9 |
| capsule | 98.90 | 98.8 | 92.99 | 95.5 |

Pixel AUROC is within 0.35 of the paper for all three categories. AU-PRO differs by −1.9, +1.2 and −2.5 points. Our AU-PRO is our own implementation and was not compared with the procedure behind the paper's Table S3, so these gaps are reported, not interpreted.

## 4. Runtime and memory

The gate ran from 16:55:30 to 17:07:31 (12 min 1 s), one category after another, each in its own process. Runtimes come from `record.json`; per-image values are the batch time divided by 2.

| Category | Embed train | Coreset | Predict test | Total | Per image (mean / p95) | Bank (patches → coreset) | Bank bytes |
|---|---:|---:|---:|---:|---|---|---:|
| screw | 105.6 s | 118.9 s | 56.0 s | 290.2 s | 0.292 / 0.363 s | 250,880 → 2,508 | 10.3 MB |
| pill | 80.5 s | 76.6 s | 53.5 s | 219.1 s | 0.254 / 0.313 s | 209,328 → 2,093 | 8.6 MB |
| capsule | 66.9 s | 50.6 s | 45.1 s | 169.8 s | 0.245 / 0.311 s | 171,696 → 1,716 | 7.0 MB |

Memory of each worker process. The peak working set is recorded by the runner (`peak_rss_bytes`). The other columns come from an external sampler run every 5 s ([monitoring/](../results/reproduction/monitoring/); script `sampler.ps1`, data `resources.csv`).

| Category | Peak working set | Peak paged (committed private) | System free RAM, min | System commit, max / limit | Pagefile in use |
|---|---:|---:|---:|---:|---:|
| screw | 2,898 MB | 3,859 MB | 1,646 MB* | 23,352 / 26,302 MB* | 932–1,368 MB* |
| pill | 2,460 MB | 3,383 MB | 3,389 MB | 19,395 / 23,374 MB | 932–948 MB |
| capsule | 2,138 MB | 3,062 MB | 3,547 MB | 19,436 / 23,374 MB | 947–957 MB |

\* The sampler started at 16:58:47, 3 min 17 s after screw began. The per-process peaks are cumulative, so they cover the whole screw run. The system columns cover only its last 1 min 46 s.

**Memory pressure.** During screw, other programs (VS Code, Chrome, Edge, another editor) held about 11 GB and only 1.5–1.6 GB of RAM was free. The pagefile in use rose by about 0.4 GB, and committed private memory (3.9 GB) exceeded the working set (2.9 GB). Consequences:
- The **peak working set understates what a run needs** when memory is short, because Windows counts only the part held in physical RAM. Peak committed memory (3.1–3.9 GB) is the better upper figure for planning.
- **Runtimes, screw's especially, may include paging delay.** They describe this machine on this day, not a benchmark, and they are not the latency measurement of protocol QR5.
- **The AUROC values are not affected.** Paging changes speed, not arithmetic.

No error, warning or interruption appeared in the runner's console ([runner_console.log](../results/reproduction/monitoring/runner_console.log)). Every worker exited with code 0. A worker's stderr is kept only when the worker fails, so a warning from a worker that succeeded would not have been saved.

## 5. Evidence

| File | Content |
|---|---|
| `results/reproduction/{screw,pill,capsule}/scores.csv` | one row per test image: image ID, defect type, label, raw score (`repr` float), no threshold |
| `results/reproduction/{screw,pill,capsule}/record.json` | commit and clean flag, config and its SHA-256, seed, bank and test image IDs, library versions, hardware, runtimes, peak RAM, bank size, metrics, weights hash, reference commit |
| `results/reproduction/gate.json` | dataset readiness (FULL_PASS), metrics and status per category, gaps, mean gap, overall verdict |
| `results/reproduction/history/gate_NOT_RUN_before_9a32bee.json` | the previous NOT RUN record, kept before it was overwritten (also in Git history) |
| `results/reproduction/monitoring/` | sampler script, 5-second samples, runner console |
| `results/datasets/mvtec_ad_check.json` | verifier report (FULL_PASS) |

Every record names commit `9a32beef863f8dd3c03d3033c260587cff6e80e9` with `dirty: false`. The test image IDs in each `scores.csv` are unique and match `record.json`. The counts (160, 167, 132 test images) match the dataset.

## 6. Discrepancies and limitations

1. **Two tolerances.** The project subject (GO/NO-GO 1) says "reproduit sur 3 catégories à ± 1 point". The frozen gate, from chunk 08, uses ± 2 per category and ± 1 on the mean. Under ± 1 per category, screw fails by 0.09 points. This report does not choose between them. The frozen rule was set before the run and is applied as written.
2. **Cause of the screw gap: not established.** Two facts point to a gap between the paper's table and the authors' released code, not to our implementation:
   - Our implementation agreed with that code on synthetic data, including identical coreset indices (§2).
   - The paper describes an image-score re-weighting (Eq. 7) that the released code does not implement, and neither do we.

   Running the authors' code itself on MVTec screw would test this directly. It was not run: it is a separate run, to be approved first.
3. **One seed.** The gate is defined at seed 0, so other seeds were not run. Screw is the category with the lowest published score. How much it varies across coreset seeds is not measured here.
4. **CPU, not GPU.** The reference uses faiss; we use exact torch nearest neighbours. The equivalence check found differences of at most 5e-7 relative on scores.
5. **Memory pressure** during screw (§4): runtimes and the working-set peak should be read with that in mind.
6. **Reference-equivalence test skipped** in this run of the suite: it needs a clone of the reference code. Its last recorded result is `check.json`.

## 7. Validation

| Check | Result |
|---|---|
| Regression suite, as in CI | 121 tests, OK, 2 skipped (MVTec service fixture without `MVTEC_AD_ROOT`; reference clone) |
| Regression suite with `MVTEC_AD_ROOT` set | 121 tests, OK, 1 skipped (reference clone); `test_real_prediction_and_calibration` ran on real MVTec images and passed |
| Frozen protocols | `PROTOCOL.md`, `protocol.toml`, `protocol_v2.2.toml`, `reproduction.toml`: no difference from `protocol-v2.2-frozen`; tags `protocol-v2.1-frozen` → `5152ec1`, `protocol-v2.2-frozen` → `9cfb034` |
| Code and configuration | no change in `src/`, `experiments/`, `configs/` since `9a854b8` |
| main | `733f2c4`, untouched |
| CI | GitHub Actions `verify.yml` on `9122dec` (gate results): [run 52572642307](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52572642307), success |

## 8. Reproduce

From the repository root in PowerShell, with the dataset at the approved path:

```powershell
.venv\Scripts\python experiments\verify_datasets.py mvtec_ad --out results\datasets\mvtec_ad_check.json
git status --short                      # must be empty: the run records the commit
.venv\Scripts\python experiments\reproduce_patchcore.py
.venv\Scripts\python -m unittest discover -s tests -t . -v
```

Do not pass `--random-weights` or `--allow-dirty`. Optional, to record memory as in §4, run this in a second window before the gate and create the stop file afterwards:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File results\reproduction\monitoring\sampler.ps1 -Out resources.csv -Stop STOP_SAMPLER
```

## 9. Not run

B1, B2, B3, Reverse Distillation, ADShift and every other method; the other 12 MVTec categories; any M2AD image. None of these runs before the review approves this milestone.
