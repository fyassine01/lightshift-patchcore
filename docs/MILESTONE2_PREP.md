# Milestone 2 preparation

Status on 29 December 2026, branch `milestone-2-prep` (from the protocol freeze `5152ec1`).
This document describes the **preparation**. At the time of writing, MVTec AD was not on this machine, no PatchCore model had been trained on real images, and the reproduction gate was NOT RUN.

**Update, 29 December 2026: the gate has run.** MVTec AD was installed and verified (FULL_PASS), and the gate gave **PASS** under the frozen rule at commit `9a32bee`: screw 95.31, pill 97.41, capsule 97.69 (image AUROC %), mean gap −0.33. Screw is 0.09 outside the subject's ± 1 reading. Results and limitations: [MILESTONE2_FINAL_REPORT.md](MILESTONE2_FINAL_REPORT.md). The text below describes the preparation as it was before the run.

Review of 29 December 2026: CPU reproduction and storage approved (§8). No competing method is run before the gate passes.

## 1. Hardware (measured on this machine)

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 PRO 5650U, 6 cores, 12 threads |
| RAM | 14.8 GB |
| GPU | none usable by torch (integrated AMD Radeon; torch 2.15.0+cpu, no CUDA) |
| Free disk on C: | 22.9 GB |
| Software | Windows 11, Python 3.12.10, torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy 2.5.5, faiss-cpu 1.16.1 (reference check only) |

Measured cost, synthetic images only (`results/patchcore_reference/check.json`): building a bank from 6 images (4,704 patches, 1 % coreset) took 2.1–2.6 s on 4 threads. A bank before the coreset holds 784 × 1024 float32 per training image = 3,211,264 bytes (3.2 MB) per image. These are measurements and arithmetic, not results.

Decisions (review, 29 December 2026): the gate runs on this CPU, screw, pill and capsule one after another; datasets live under `C:\datasets\LightShift-PatchCore\`, outside Git; M2AD is not downloaded onto C:.
- 22.9 GB free is enough for VisA (archive 1.93 GB) and MVTec AD, but **not** for one M2AD category (one zip is about 15–18 GB, plus its extracted files).
- An M2AD category has 3,600 training images over all views and lightings (11.6 GB of features before the coreset). Our single-view protocol uses one view, i.e. 1/12 of that.

## 2. Pretrained weights

| Item | Value |
|---|---|
| Model | torchvision `wide_resnet50_2`, `IMAGENET1K_V1` (what `pretrained=True` loads in the reference) |
| URL | https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth |
| Size | 138,223,492 bytes |
| SHA-256 | `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8` |
| Check | `lightshift.patchcore.verify_weights()` checks the full SHA-256 before every load; torchvision's own `check_hash` passed too |
| Cached at | `%USERPROFILE%\.cache\torch\hub\checkpoints\` (not in the repository) |

## 3. PatchCore reconciled with the authors' code

New module: [src/lightshift/patchcore.py](../src/lightshift/patchcore.py). It follows [amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection) at commit `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`. The old pipeline (`imaging.Encoder`, `detector.py`) is unchanged and is still what the archived v1 results use; it is **not** used for milestone 2.

| Step | Old pipeline (audit W3) | Reference code | New module |
|---|---|---|---|
| Image | resize 224 × 224, no crop | Resize(256), CenterCrop(224) | same as reference |
| Features | layer2 + layer3, `avg_pool2d` 3 × 3 on 1536 channels | Unfold 3 × 3 per layer, layer3 grid resized to layer2 grid, adaptive average pooling to 1024 per layer, then to 1024 | same as reference |
| Coreset | 32-d projection, 1 start, bank from 89 images | 128-d random projection, 10 random starts, start distance = mean | same as reference |
| Patch score | L2 distance | squared L2 (faiss `IndexFlatL2`), k = 1 | squared L2 (torch), k = 1 |
| Image score | max | max (no Eq. 7 reweighting) | max |
| Map | — | bilinear to 224, Gaussian σ = 4 | same as reference |

### 3.1 Equivalence check (run)

Command: `python experiments/check_patchcore_reference.py --reference <clone at fcaa92f> --out results/patchcore_reference/check.json`. It runs the authors' classes and ours on the same synthetic MVTec-style folder (6 training images, 4 test images, real WRN50 weights), at 1 % and 10 % coreset. Result in [results/patchcore_reference/check.json](../results/patchcore_reference/check.json):

| Stage | Max difference (1 % / 10 %) |
|---|---|
| Image tensors (reference `MVTecDataset` vs our transform) | 0.0 / 0.0 |
| layer2 and layer3 features | 0.0 / 0.0 |
| Patch embeddings (4,704 × 1024) | 0.0 / 0.0 |
| Coreset indices, in order | identical (47 / 470) |
| Memory bank | 0.0 / 0.0 |
| Image scores (relative to max) | 5.0e-7 / 2.9e-7 |
| Segmentation maps (relative to max) | 6.6e-7 / 7.5e-7 |

The score difference comes from faiss and torch summing float32 values in a different order. The AUROC of 1.0 on these synthetic images is not a benchmark result.

Finding: iterating a PyTorch `DataLoader` draws one number from the global torch generator, before the coreset projection is created. Fed a plain list, the projection and hence the coreset differ (`same_indices_without_dataloader: false`). Our runs therefore build the bank through a `DataLoader` (batch 2, no shuffle), after `fix_seeds(seed)`, as `run_patchcore.py` does.

Test: `tests/test_patchcore.py` (13 tests). The equivalence test runs when `LIGHTSHIFT_PATCHCORE_REF` points at the clone and faiss is installed (`requirements-reference.txt`); CI skips it.

### 3.2 Differences between the paper, the README and the code

| Point | Source | What we do |
|---|---|---|
| Image score reweighting (Eq. 7) | paper, Eq. 7; absent from the code | no reweighting, as the code |
| `--anomaly_scorer_num_nn` | `run_patchcore.py` passes it as `anomaly_scorer_num_nn`, `PatchCore.load` expects `anomaly_score_num_nn`; the value is ignored | k = 1, the value every reference run actually used |
| WR50 command in the README | uses `-p 0.1` (10 %); the gate is at 1 % (Table S1 row PatchCore-1) | `-p 0.01` |
| Score normalisation | `run_patchcore.py` min-max scales test scores before AUROC | not needed: a monotone map does not change AUROC. Raw scores are saved |
| Seeds | `fix_seeds(0)` before each category | same |

## 4. Reproduction targets (checked against the paper PDF)

Source: arXiv 2106.08265v2, PDF SHA-256 `371ef2388859aa2a102442c37f55cc6f4a87350ae83036b3174ea0726c3ccddd`, page 15, Table S1, row "PatchCore-1". `pdftotext -raw` and `-table` give the same row. All 15 values agree with the summary used earlier. Full rows (image AUROC, pixel AUROC Table S2, PRO Table S3) are in [configs/reproduction.toml](../configs/reproduction.toml).

| Category | Image AUROC, 1 % (paper) |
|---|---|
| screw | 96.4 |
| pill | 97.0 |
| capsule | 98.0 |

Gate (`lightshift.reproduction.gate_verdict`): PASS only if all three are measured, each is within ± 2 points and the mean of the three is within ± 1 point. A missing category gives NOT RUN. Paper settings stated in the PDF: resize 256, centre crop 224, no augmentation, WideResNet50 blocks 2 and 3, faiss; MVTec AD has 5,354 images, 1,725 in the test set (paper, experiments section, "Datasets").

### 4.1 Gate runner

Command: `python experiments/reproduce_patchcore.py` (root from `MVTEC_AD_ROOT`, else `C:/datasets/LightShift-PatchCore/MVTec-AD`). It checks the folder structure, refuses an uncommitted working tree, then runs each category in its own process, one after another, with the authors' configuration (`PatchCoreConfig()` defaults, seed 0; seeding, backbone construction and DataLoader in the reference order). Per category, under `results/reproduction/<category>/`:

- `scores.csv`: raw image scores with image IDs, defect type and label, no threshold;
- `record.json`: commit and dirty flag, configuration and its SHA-256, seed, image IDs of bank and test, package versions, hardware, runtimes (train embedding, coreset, test scoring, per-image mean and p95), **peak RAM** of the process, bank size and bytes, metrics.

`results/reproduction/gate.json` gives PASS / FAIL / NOT RUN per category and overall. Image AUROC (our `metrics.auroc`, ×100) decides. Pixel AUROC and AU-PRO@0.30 are secondary (all test images; a mask pixel is defective when its value is 1 after resizing, the reference's int cast).

**Result before the run: NOT RUN** (`dataset root not found`). **Result of the run (29 December 2026, `9a32bee`): PASS** under the frozen rule: screw 95.3064, pill 97.4086, capsule 97.6865; see [MILESTONE2_FINAL_REPORT.md](MILESTONE2_FINAL_REPORT.md). Smoke test on synthetic data with random weights: `ReproductionRunnerTests` (raw scores, record, peak RAM, no verdict from random weights).

## 5. Datasets

Paths are read from `MVTEC_AD_ROOT`, `VISA_ROOT` and `M2AD_ROOT` ([configs/datasets.toml](../configs/datasets.toml)). Check a copy with `python experiments/verify_datasets.py <mvtec_ad|visa|m2ad>`. Statuses: FULL_PASS (complete dataset), GATE_PASS (MVTec screw, pill and capsule each valid), PARTIAL (valid subset, required categories missing), FAIL (corrupt or inconsistent), NOT RUN (unavailable). The gate runner runs only on FULL_PASS or GATE_PASS. Today: VisA **FULL_PASS**; MVTec AD **FULL_PASS** (installed 29 December 2026; NOT RUN before that); M2AD **NOT RUN** (not downloaded). An earlier version said PASS for a partial copy; see VERIFICATION.md, "Dataset readiness".

### 5.1 MVTec AD (gate)

- Licence: CC BY-NC-SA 4.0 (MVTec page). The download needs your acceptance of the licence on mvtec.com; the data must not go into this repository or a Docker image.
- Location (approved): `C:\datasets\LightShift-PatchCore\MVTec-AD\<category>\...`. Installed on 29 December 2026 from the official archive (SHA-256 `cf4313b1…cd3d`) after a team member accepted the licence; verifier FULL_PASS.
- Official split: the folders. `<category>/train/good` is training; `<category>/test/<type>` is test; masks are `ground_truth/<type>/<name>_mask.png`. This is what the reference `MVTecDataset` reads.
- Per-category counts: **NOT VERIFIED**. No primary source could be read today (Springer 503 three times, CVF 403). The verifier counts the files and checks the paper totals (5,354 / 1,725) when all 15 categories are present.

### 5.2 VisA (development)

Verified from `split_csv/1cls.csv` (SHA-256 `a48557e6…2995`): 10,821 rows; train 8,659 normal; test 962 normal and 1,200 anomalous; per-object counts in `configs/datasets.toml`. CC BY 4.0.

**Downloaded and verified** (29 December 2026) at `C:\datasets\LightShift-PatchCore\VisA` (outside Git): archive `VisA_20220922.tar`, 1,929,840,640 bytes (equal to the server's size), SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` (no published hash to compare with); 12,122 entries, none with an absolute or `..` path. `python experiments/verify_datasets.py visa`: **FULL_PASS**. The archive's own `split_csv/1cls.csv` has the same SHA-256 as the GitHub copy, all files it lists exist, and the 12 per-object counts match ([visa_check.json](../results/datasets/visa_check.json)). The archive is kept in `VisA\_archive\`; C: has 18.4 GB free after extraction.

### 5.3 M2AD: naming and official split (verified from the official metadata)

Source: `jsons.zip` from the Hugging Face dataset (1,100,022 bytes, SHA-256 `bbeaa75c…5980`), containing `meta_unsupervised.json` (SHA-256 `272357f1…e584`). Summary from `python experiments/inspect_m2ad_metadata.py`: [results/m2ad_metadata/summary.json](../results/m2ad_metadata/summary.json). Only the metadata was read; no image was downloaded.

| Item | Observed |
|---|---|
| Image path | `<Category>/<Good or NG>/<specimen>/A<view>_I<illumination>.png`, e.g. `Bird/Good/000/A000_I01.png`; all 119,760 records agree with their `view` and `illumination` fields |
| Views | 12: 000, 030, …, 330 (degrees) |
| Illuminations | 10: 01–10 |
| Specimen | the folder name. Normal: `000`–`049`. Defective: defect types and index, e.g. `scratch_1_000`, `damage_1_hole_1_scratch_1_003`. No two defective folders share their last 3 digits |
| Masks | `<Category>/GT/<specimen>/A<view>_mask.png`: one mask per specimen and view, shared by the 10 illuminations |
| Official split | train = 60 % of the normal specimens (30 per category; Dice 29), all 120 images each; test = the other normal specimens and all defective ones. Train and test specimens are disjoint; train has normal images only |
| Totals | train 35,880 images (299 specimens); test 24,000 normal (200 specimens) and 59,880 defective (499 specimens) |

Facts that matter for our single-view cross-illumination protocol:
1. **The release has 998 specimens and 119,760 images; the paper says 999 and 119,880.** Checked against the zips themselves: their tables of contents, read with HTTP range requests (`experiments/list_m2ad_archives.py`, [archive_listing.json](../results/m2ad_metadata/archive_listing.json)), list exactly the metadata's images and masks. Dice has 49 normal specimens (`033` absent), Holder 49 defective ones. The paper's image counts are consistent with one missing defective specimen (details: [PROTOCOL_v2.2_PROPOSAL.md](PROTOCOL_v2.2_PROPOSAL.md) §4).
2. **`image_anomaly` depends on the view.** Inside a defective specimen, the views where the defect is not visible have `image_anomaly = 0` (e.g. Bird: 1,450 of 6,000 defective-specimen images). It never changes across illuminations.
3. **`detectable` depends on the illumination.** For 1,396 (specimen, view) pairs it is true under some lightings and false under others. Illumination 07 has the most non-detectable images (863). Caveat: 94 % of abnormal images are flagged detectable in the release against about 75 % in the paper, and the authors' code sets the flag to true by default. Protocol v2.2 therefore uses it only as the secondary `release_detectable_flag`.
4. **Normal specimens are few.** Each category has 49–50. Bank, source calibration, target pool and test are disjoint by specimen, and the target pool needs n + 10 specimens (PROTOCOL.md §4). Specimens left for bank + source calibration + test normals: n = 10 → 30; n = 20 → 20; n = 30 → 10; n = 50 → impossible (the cell is NOT RUN by the frozen rule).

## 6. What was run for this preparation

| Item | Command | Result |
|---|---|---|
| Reference equivalence | `experiments/check_patchcore_reference.py` | PASS (section 3.1) |
| M2AD metadata | `experiments/inspect_m2ad_metadata.py` | all name, field and split checks true |
| Unit tests | `python -m unittest discover -s tests -t .` | 121 tests: 119 pass, 2 skipped (MVTec data; reference clone). With the clone, the equivalence test passes too |
| Paper targets | `pdftotext -raw` on the v2 PDF | Table S1 1 % row read |
| M2AD zip listings | `experiments/list_m2ad_archives.py` | 10 archives, 3–4 range requests each: listings equal the metadata |
| Gate runner | `experiments/reproduce_patchcore.py` | NOT RUN at preparation time. Later run: PASS (frozen rule), see the final report |
| Dataset readiness | `experiments/verify_datasets.py` | VisA FULL_PASS; MVTec AD NOT RUN at preparation time, FULL_PASS after installation; M2AD NOT RUN |

## 7. NOT RUN

- PatchCore on the 12 MVTec AD categories outside the gate (the gate itself has now run: see the final report).
- Any competing method (review: not before the gate passes).
- Any download of M2AD images (MVTec AD was downloaded and verified on 29 December 2026).
- `verify_datasets.py` on a real copy of M2AD.

## 8. Decisions

Taken (review, 29 December 2026):
1. Hardware: the Ryzen 5 CPU, categories one after another, authors' configuration, runtime, peak RAM, environment and commit recorded.
2. Paths: MVTec AD `C:\datasets\LightShift-PatchCore\MVTec-AD`, VisA `C:\datasets\LightShift-PatchCore\VisA`, outside Git. M2AD not on C:.
3. M2AD rules: protocol **v2.2 frozen** with the review's amendments ([PROTOCOL.md §7](PROTOCOL.md), `configs/protocol_v2.2.toml`, tag `protocol-v2.2-frozen`); v2.1 unchanged. Primary recall `view_visible_defect_recall`; `release_detectable_flag` secondary; `all_specimen_end_to_end_recall` as a system diagnostic. M2AD image experiments are blocked in code until the gate passes and the VisA selection is frozen.

Open:
1. Download of MVTec AD after your licence acceptance.
2. Request to the M2AD authors for their detectability files and the 999th specimen: draft ready, [M2AD_AUTHOR_REQUEST.md](M2AD_AUTHOR_REQUEST.md), to be sent by the team.
3. A drive other than C: for M2AD (one category: about 15–18 GB zipped).
