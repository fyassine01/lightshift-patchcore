# LightShift-PatchCore: experimental protocol v2

Status: **proposed** (29 December 2026). It becomes **frozen** when the team and the supervisor approve it, before any final run. Machine-readable version: [configs/protocol.toml](../configs/protocol.toml), checked by `lightshift.config.check_protocol` and by `tests/test_runlog_config.py`.

Sources: docs/chunk01–10 (chunk10 wins, then the latest chunk) and the decisions of the user at the end of milestone 0. B4 is out of scope.

## 1. Question

With only **n** checked normal images under a new lighting, how should they be shared between correcting the detector (B2) and calibrating the threshold (B3), to keep false alarms under α and detect as many defects as possible? (docs/chunk10.md)

## 2. Decisions

| # | Decision | Source | Status |
|---|---|---|---|
| P1 | α = 10 % | user, milestone 0 | decided |
| P2 | At least 9 calibration images (= ⌈1/α⌉ − 1). Fewer is refused with an error, never an infinite threshold | chunk 02, 07 | decided, implemented in `conformal.py` |
| P3 | Total budget n ∈ {10, 20, 30, 50} target normal images. **Every method gets the same n images**, the simple baselines included | user; chunk 06 | decided |
| P4 | Allocation (n_correction, n_calibration), n_correction + n_calibration = n. Grid in `configs/protocol.toml`; n_correction = 0 is the control "calibration only" | user; chunk 10 | decided (grid: proposal) |
| P5 | Correction and calibration images are disjoint inside every draw | chunk 02, 04 | decided, implemented in `splits.draw_allocation` |
| P6 | 200 calibration draws per (budget, allocation); at least 20 correction draws | user; chunk 05 | decided |
| P7 | The best allocation (and B2 variant) is chosen on **VisA + synthetic shifts only**, never on a final test set, then frozen | user; chunk 04 | decided |
| P8 | Selection rule on VisA: highest mean recall among allocations with mean FPR ≤ α + 0.02; tie → larger n_calibration | this document | **proposal, to approve** |
| P9 | Primary metrics: real FPR vs α and defect recall at the calibrated threshold, over the draws (mean, 5th and 95th percentile) | user; chunk 05 | decided |
| P10 | Complementary: image AUROC per lighting (never mixed), AU-PRO at FPR 0.30 and 0.05. Secondary: F1, AP with the defect rate, pixel AUROC | user; chunk 02, 05 | decided |
| P11 | Bootstrap 95 % intervals over **categories**; Wilcoxon signed-rank paired by category; Holm for the exploratory comparisons | chunk 05 | decided |
| P12 | Main comparison (one, fixed now): B2 + B3 at the frozen allocation vs B3 only (all n to calibration), same n, α = 10 % | user; chunk 05 | decided (wording below: proposal) |
| P13 | B1 is never tested on a shift family present in its bank ("leave one family out"); enforced by `shifts.check_unseen` | chunk 05, 10 #6 | decided, implemented |
| P14 | ≥ 5 seeds for split and coreset | chunk 05 | decided |
| P15 | All categories reported, including failures and those where vanilla wins | chunk 06, 09 | decided |
| P16 | Every run logs commit, config hash, seed, image IDs per group, versions, hardware; raw scores saved | chunk 07 | decided, implemented in `runlog.py` |
| P17 | No expensive experiment and no milestone 2 claim before PatchCore matches the authors' reference configuration (docs/AUDIT.md, W3) | user | decided |

### Main comparison (P12), written before any run

- **Treatment:** PatchCore + B2 + B3, with the B2 variant and the allocation selected on VisA.
- **Control:** PatchCore + B3 only, all n images used for calibration.
- **Primary endpoint:** recall at the calibrated threshold, mean over 200 calibration draws, per category.
- **Validity condition:** a method whose mean FPR over draws exceeds α + 0.02 fails, whatever its recall.
- **Test:** Wilcoxon signed-rank, two-sided, paired by category, at each budget n. **Proposal:** the main budget is n = 20; the other budgets are exploratory.
- **Datasets:** M2AD (real lighting, 10 categories) and MVTec AD + synthetic shifts (15 categories). With 10 categories, M2AD can reach p ≤ 0.05 only if the treatment wins on almost all of them (chunk 05).

## 3. Benchmarks (point 5 of the milestone 0 review)

The specification uses **both** datasets, with different roles. They are not interchangeable.

| | M2AD | MVTec AD 2 |
|---|---|---|
| Full name | **Multi-View Multi-Illumination Anomaly Detection** | MVTec AD 2 |
| Reference | Cao et al., "Visual Anomaly Detection under Complex View-Illumination Interplay: A Large-Scale Benchmark", [arXiv 2505.10996](https://arxiv.org/abs/2505.10996), 2025 | Heckler-Kram et al., IJCV 2026, [DOI](https://doi.org/10.1007/s11263-026-02743-0) |
| Size (from the source) | 119,880 images, 999 specimens, 10 categories, 12 views, 10 illumination settings | 8 scenarios, more than 8,000 images |
| Role here | **Main real-lighting benchmark** (chunk 04, 10) | Complementary (chunk 04) |
| Why | Lighting known per image (to check in the files), enough normal images for n = 50 | Public test part has few normal images per lighting; lighting not documented on the private part |
| Published protocols | M2AD-Synergy (fusion of configurations) and M2AD-Invariant (single-image robustness) | Public part evaluated locally; private part only on benchmark.mvtec.com |
| Our protocol | **Own protocol, not comparable to published M2AD numbers:** one view; bank under one reference illumination; correction, calibration and test under each other illumination; split by specimen | Vanilla, B1 and B2b (per image) only on the server; B2a/B2c/B3 need the lighting per image |
| Licence | Hugging Face copy says Apache-2.0; to confirm with the authors (chunk 04) | CC BY-NC-SA 4.0 |

Checked on 29 December 2026 against the arXiv abstract page, the Hugging Face card and the MVTec page. **Not yet checked:** M2AD training split of the published protocols, its folder naming (specimen, view, illumination), its category names; whether MVTec AD 2 public test files give the lighting. These are checked when the data is downloaded.

## 4. Data groups

Four required groups, disjoint **by scene** (`lightshift.splits`): bank, correction, calibration, test. Optional: source_calibration (fixed source threshold of the vanilla baseline, disjoint from the bank, chunk 04), validation. Correction and calibration are drawn from one target pool for each draw.

| Dataset | Scene | Bank | Source calibration | Target pool | Test |
|---|---|---|---|---|---|
| MVTec AD + shifts | original image | remaining training normals | 20 training normals | 80 training normals, shifted | official test set, shifted |
| M2AD | specimen | normal specimens, reference illumination | normal specimens, reference illumination | normal specimens, target illumination | remaining normal specimens + all defective specimens, target illumination |
| VisA + shifts (development) | image | as MVTec AD | as MVTec AD | as MVTec AD | official test split, shifted |

A budget n is run for a category only if its target pool has at least n + 10 scenes; otherwise that cell is reported **NOT RUN (too few images)**. Example: MVTec AD toothbrush has 60 training images (chunk 03). For n close to the pool size, the draws overlap a lot; their spread then describes this pool, not all possible pools.

Milestone 2 (reproduction) uses the authors' setting: the bank is built from **all** training images. The groups above apply from milestone 3 on.

## 5. Synthetic shifts

Deterministic, no random number. Pixels do not move, so the masks stay valid (except `perspective`). `temperature` is refused on greyscale categories (grid, screw, zipper). Values are those of the v1 study; v2 reproduces v1 bit for bit (checked on random images at 3 sizes, 29 December 2026).

| Family | Parameter | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| brightness | PIL `ImageEnhance.Brightness` factor | 0.8 | 0.6 | 0.4 |
| contrast | PIL `ImageEnhance.Contrast` factor | 0.8 | 0.6 | 0.4 |
| gamma | exponent on [0, 1] intensities | 1.35 | 1.70 | 2.05 |
| temperature | gains (R, G, B) | (1.09, 1, 0.86) | (1.18, 1, 0.72) | (1.27, 1, 0.58) |
| shade | horizontal gain, left → right | 0.77 → 1 | 0.54 → 1 | 0.31 → 1 |
| blur (limit case) | Gaussian radius, px | 1 | 2 | 3 |
| perspective (limit case, moves pixels) | coefficient / image width | 0.18 | 0.36 | 0.54 |

Levels that erase a defect visually are removed after a visual check at the highest level (chunk 06, pitfall 7), before the protocol is frozen.

## 6. Change log

| Date | Version | Change |
|---|---|---|
| 2026-12-29 | 2.0 proposed | First version, after the milestone 0 audit. v1 results (α = 5 %, F1, 3 categories) kept as archive. B1 robustness claim withdrawn (docs/AUDIT.md, W1). |
