# LightShift-PatchCore: experimental protocol v2.2

Status: **v2.2 FROZEN** on 29 December 2026, after the M2AD protocol review. v2.2 is v2.1 unchanged (sections 1–5) plus the M2AD rules of **section 7**.

| v2.2 freeze record | Value |
|---|---|
| Version | 2.2 (active) |
| Configuration | [configs/protocol_v2.2.toml](../configs/protocol_v2.2.toml) = every v2.1 value + the `[m2ad]` table |
| Configuration hash | `a39069a044b6ab7e173c4d5f793bc29f2a151cecc8d221e40ccafc00db9c1a5c` (`lightshift.runlog.config_hash`) |
| Lock file | [configs/protocol_v2.2.lock.json](../configs/protocol_v2.2.lock.json) |
| Freeze commit | git tag `protocol-v2.2-frozen` |
| v2.1 kept | `configs/protocol.toml` and `configs/protocol.lock.json` byte-identical to the v2.1 freeze; tag `protocol-v2.1-frozen` kept. `config.check_v21_preserved` fails if v2.1 changes on disk or if v2.2 changes any v2.1 value |

v2.1 record, unchanged:

| Freeze record | Value |
|---|---|
| Version | 2.1 |
| Configuration hash | `2b07012e3768b91d733f9f586c8fd739b267feedd20ea71ceb1c05b6381e9588` (SHA-256 of the parsed [configs/protocol.toml](../configs/protocol.toml), `lightshift.runlog.config_hash`) |
| Reviewed implementation | commit `9a34db2` (CI run 52538575775, success). The freeze commit changes only: `status`, where the VisA selection is stored (`config.require_frozen_selection`, its test) and the lock check (`config.check_frozen`, one test) |
| Freeze commit | git tag `protocol-v2.1-frozen` |
| Lock file | [configs/protocol.lock.json](../configs/protocol.lock.json); `tests/test_reliability.py` fails if the protocol is edited |

Any change from now on needs a new version (2.3), a new lock and an entry in the change log. The VisA selection result is **not** written into the frozen file: it goes once into `configs/visa_selection.json` (P21).

Machine-readable version: [configs/protocol.toml](../configs/protocol.toml), checked by `lightshift.config.check_protocol` and `check_frozen`.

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
| P8 | Selection rule on VisA: highest mean recall among allocations **accepted** by the engineering margin (P18); tie → larger n_calibration | this document; review | decided |
| P9 | Primary metrics: real FPR vs α and defect recall at the calibrated threshold, over the draws (mean, 5th and 95th percentile) | user; chunk 05 | decided |
| P10 | Complementary: image AUROC per lighting (never mixed), AU-PRO at FPR 0.30 and 0.05. Secondary: F1, AP with the defect rate, pixel AUROC | user; chunk 02, 05 | decided |
| P11 | 95 % intervals with **specimen-level, dependence-aware resampling**: per category, cluster bootstrap over specimens; overall, two-stage bootstrap (categories, then specimens). Wilcoxon signed-rank paired by category; Holm for exploratory comparisons | chunk 05; review | decided, implemented in `metrics.py` |
| P12 | Main comparison (one, fixed now): B2 + B3 at the frozen allocation vs B3 only (all n to calibration), **n = 20**, α = 10 % | user; chunk 05; review | decided |
| P13 | B1 is never tested on a shift family present in its bank ("leave one family out"); enforced by `shifts.check_unseen` | chunk 05, 10 #6 | decided, implemented |
| P14 | ≥ 5 seeds for split and coreset | chunk 05 | decided |
| P15 | All categories reported, including failures and those where vanilla wins | chunk 06, 09 | decided |
| P16 | Every run logs commit, config hash, seed, image IDs per group, versions, hardware; raw scores saved | chunk 07 | decided, implemented in `runlog.py` |
| P17 | No expensive experiment and no milestone 2 claim before PatchCore matches the authors' reference configuration (docs/AUDIT.md, W3) | user | decided |
| P18 | **Engineering acceptance margin** 0.02: a mean FPR over draws ≤ α + 0.02 is *accepted*. Fixed in advance. It is **not a statistical guarantee** (§2.1) | review | decided |
| P19 | Two guarantees, reported as two methods and never merged: **B3** (conformal, marginal) and **B3-tol** (95 % tolerance limit) (§2.1) | chunk 10; review | decided, implemented |
| P20 | FPR validated only with enough **independent normal test units** (specimens, not images); otherwise the result is flagged **LOW SAMPLE** (§4.1) | chunk 04; review | decided, implemented |
| P21 | The selected allocation and B2 variant are written once into `configs/visa_selection.json`, with the VisA run, its commit and this protocol's hash, **before** any M2AD run; evaluation scripts refuse to start otherwise | review | decided, implemented (`require_frozen_selection`) |

### Main comparison (P12), written before any run

- **Treatment:** PatchCore + B2 + B3, with the B2 variant and the allocation selected on VisA.
- **Control:** PatchCore + B3 only, all n images used for calibration.
- **Budget:** n = 20 (primary). Budgets 10, 30 and 50 are exploratory.
- **Primary endpoint:** recall at the calibrated threshold, mean over 200 calibration draws, per category.
- **Acceptance condition:** a method whose mean FPR over draws exceeds α + 0.02 is not accepted, whatever its recall. This is the engineering margin P18, not a guarantee.
- **Test:** Wilcoxon signed-rank, two-sided, paired by category, at n = 20.
- **Datasets:** M2AD under our **custom single-view cross-illumination protocol** (10 categories) and MVTec AD + synthetic shifts (15 categories). With 10 categories, M2AD can reach p ≤ 0.05 only if the treatment wins on almost all of them (chunk 05).

### 2.1 What is guaranteed, and what is not

| Method | Statement | Holds for | Needs |
|---|---|---|---|
| B3 (conformal) | E[FPR] ≤ α, i.e. ≤ 10 % **on average over calibration draws** | exchangeable calibration and test normals | n_cal ≥ 9 |
| B3-tol (tolerance limit) | P(FPR ≤ α) ≥ 95 % **for the calibration set actually drawn** | same | n_cal ≥ 29 |
| Engineering margin (P18) | measured mean FPR ≤ α + 0.02 is accepted | nothing: a decision rule fixed in advance | — |

- B3 says nothing about one given calibration set: with n_cal = 20 at α = 10 %, one set can give 21.6 % or more in 5 % of draws (95th percentile, chunk 03). The spread over draws is always reported.
- Neither guarantee covers lighting that keeps drifting after calibration (chunk 06).
- The margin never turns a measured FPR into a guarantee. With few normal test units, even an accepted FPR is flagged LOW SAMPLE (§4.1).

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
| Our protocol | **Custom single-view cross-illumination protocol.** It is **not** the official M2AD-Invariant benchmark (nor M2AD-Synergy), and its numbers are not comparable with published M2AD results. One view; bank under one reference illumination; correction, calibration and test under each other illumination; split by specimen | Vanilla, B1 and B2b (per image) only on the server; B2a/B2c/B3 need the lighting per image |
| Licence | Hugging Face copy says Apache-2.0; to confirm with the authors (chunk 04) | CC BY-NC-SA 4.0 |

Checked on 29 December 2026 against the arXiv abstract page, the Hugging Face card and the MVTec page. **Not yet checked:** M2AD training split of the published protocols, its folder naming (specimen, view, illumination), its category names; whether MVTec AD 2 public test files give the lighting. These are checked when the data is downloaded.

## 4. Data groups

Four required groups, disjoint **by scene** (`lightshift.splits`): bank, correction, calibration, test. Optional: source_calibration (fixed source threshold of the vanilla baseline, disjoint from the bank, chunk 04), validation. Correction and calibration are drawn from one target pool for each draw.

| Dataset | Scene | Bank | Source calibration | Target pool | Test |
|---|---|---|---|---|---|
| MVTec AD + shifts | original image | remaining training normals | 20 training normals | 80 training normals, shifted | official test set, shifted |
| M2AD | specimen | normal specimens, reference illumination | normal specimens, reference illumination | normal specimens, target illumination | remaining normal specimens + all defective specimens, target illumination |
| VisA + shifts (development) | image | as MVTec AD | as MVTec AD | as MVTec AD | official test split, shifted |

A budget n is run for a category only if its **target pool** has at least n + 10 scenes; otherwise that cell is reported **NOT RUN (too few images)**. This rule only ensures some variety between calibration draws. It says **nothing** about the test set, and n + 10 normal images are not enough to validate an FPR (§4.1). Example: MVTec AD toothbrush has 60 training images (chunk 03). For n close to the pool size, the draws overlap a lot; their spread then describes this pool, not all possible pools.

### 4.1 Reliability of a measured FPR

- The unit is the **independent normal test unit**: a specimen (M2AD) or an original image (MVTec AD, VisA). Images of one specimen under several views or lightings count once.
- Every FPR comes with its exact 95 % Clopper-Pearson interval (`metrics.fpr_reliability`).
- **LOW SAMPLE flag:** raised when the 95 % interval at FPR = α is wider than ± 0.02. At α = 10 % this needs **865** independent normal units (`metrics.min_units_for_margin`). In practice every per-category FPR will be flagged; only FPRs pooled over categories may pass.
- Flagged results are reported, marked "indicative", and never used to claim FPR control. Examples of what a test set can support with zero false alarms (chunk 04): 12 units → FPR < 22.1 %, 59 → < 5.0 %, 467 → < 0.7 %.

### 4.2 Confidence intervals

- **Per category:** cluster bootstrap over specimens (`metrics.cluster_bootstrap_ci`). All images of a resampled specimen are kept together.
- **Overall:** two-stage bootstrap, categories then specimens inside each (`metrics.two_stage_bootstrap_ci`).
- **Calibration-draw spread** (5th–95th percentile over the 200 draws) is reported separately: it is the variability of B3 itself, not an interval on the mean.
- Test: with 5 identical images per specimen, the specimen-level interval equals the one-image-per-specimen interval, and image-level resampling is too narrow (`tests/test_reliability.py`).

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
| 2026-12-29 | 2.0 proposed | First version, after the milestone 0 audit. v1 results (α = 5 %, F1, 3 categories) kept as archive. B1 robustness claim withdrawn (docs/AUDIT.md, W1). Commit `57bb192`. |
| 2026-12-29 | 2.1 proposed | Milestone 1 review: n = 20 primary; marginal vs tolerance guarantees separated; α + 0.02 relabelled as engineering acceptance margin; specimen-level cluster and two-stage bootstraps; LOW SAMPLE flag for FPR; VisA selection frozen before M2AD (enforced); M2AD named a custom single-view cross-illumination protocol. |
| 2026-12-29 | 2.1 **frozen** | Status set to frozen; hash `2b07012e…9588` recorded in `configs/protocol.lock.json`. Selection result moved out of the frozen file into `configs/visa_selection.json`, so that writing it later does not edit the protocol. No other rule changed. |
| 2026-12-29 | 2.2 proposed | M2AD rules proposed from the official metadata and the zip listings (docs/PROTOCOL_v2.2_PROPOSAL.md). |
| 2026-12-29 | 2.2 **frozen** | M2AD review, with amendments: primary recall `view_visible_defect_recall` (any `detectable`); `release_detectable_flag` secondary; new diagnostic `all_specimen_end_to_end_recall`; illumination `01` an index only; minimums bank 5, source calibration 9, pool n + 10, test 5; n = 20 main, 10 exploratory; exact FPR intervals and LOW SAMPLE, no FPR-control claim; 998 specimens, no imputation. New file `configs/protocol_v2.2.toml`, hash `a39069a0…1a5c` in `configs/protocol_v2.2.lock.json`. v2.1 files and tag unchanged; no v2.1 value changed (`check_v21_preserved`). |

## 7. M2AD rules (v2.2)

Approved at the M2AD protocol review (29 December 2026), with the review's amendments. Proposal and evidence: [PROTOCOL_v2.2_PROPOSAL.md](PROTOCOL_v2.2_PROPOSAL.md). Code: `lightshift.m2ad`, checks `config.check_m2ad`, `config.require_m2ad_unblocked`.

| # | Rule |
|---|---|
| M1 | Name: **custom single-view cross-illumination protocol**. Not the official M2AD-Invariant (nor M2AD-Synergy); not comparable with published M2AD numbers. |
| M2 | One view for every category: `000`. Reference illumination `01` for bank and source calibration. **`01` is an index only, not a confirmed neutral lighting condition.** Target illuminations `02`–`10`, each evaluated separately, never mixed. |
| M3 | **Primary defect recall: `view_visible_defect_recall`** = defective specimens with `image_anomaly = 1` in the view, whatever their `detectable` value. |
| M4 | **Secondary sensitivity analysis: `release_detectable_flag`** = the same, restricted to `detectable = true`. The released flag is **not** trusted as the paper's criterion (94 % flagged vs about 75 % in the paper; the authors' code defaults it to true). The authors are asked for their original detectability files ([M2AD_AUTHOR_REQUEST.md](M2AD_AUTHOR_REQUEST.md)). |
| M5 | **System diagnostic: `all_specimen_end_to_end_recall`** = all defective test specimens; a defect invisible in the view counts as a failure of the complete inspection system. Reported separately from model-level recall. |
| M6 | **Invisible defects** (`image_anomaly = 0`) are never in the normal FPR population; their count is reported separately. |
| M7 | Specimen-level allocation, disjoint by specimen: source bank ≥ 5; source calibration ≥ 9; target pool ≥ n + 10; independent normal test group ≥ 5. Defective specimens only in the test. Groups drawn from all normal specimens per category and split seed (the official 60 % split is not used). |
| M8 | Budgets: **n = 20 main**, n = 10 exploratory, n = 30 and 50 **NOT RUN** where M7 cannot be met (today: every category; §7.1). |
| M9 | Every category-level FPR carries its exact Clopper-Pearson interval and the LOW SAMPLE flag. These samples **do not** establish FPR control at α = 10 %, and no such claim is made. |
| M10 | The 998 specimens of the release are evaluated without imputation. The 999 vs 998 discrepancy is documented; that the missing specimen is a defective one is an **inference** from image counts. |
| M11 | M2AD image experiments stay **blocked** until the PatchCore reproduction gate passes and the VisA selection is frozen (`require_m2ad_unblocked`). |

### 7.1 Budget cells

50 normal specimens per category (Dice 49), `splits.specimen_feasibility`:

| n | role | target pool | source calibration | bank / test normals | status |
|---|---|---|---|---|---|
| 10 | exploratory | 20 | 9 | 10 / 11 (Dice 10 / 10) | RUN |
| 20 | main | 30 | 9 | 5 / 6 (Dice 5 / 5) | RUN |
| 30 | — | 40 | 9 | — | NOT RUN |
| 50 | — | 60 | 9 | — | NOT RUN |

With 5–6 test normal specimens per category, zero false alarms only bound the FPR below 45.1 % (5) or 39.3 % (6): every category-level FPR is LOW SAMPLE (M9).

### 7.2 Facts checked for v2.2

The v2.1 note in §3 ("not yet checked: training split, folder naming, category names") is resolved for M2AD: naming `<Category>/<Good|NG>/<specimen>/A<view>_I<illumination>.png`, official split (60 % of normal specimens, seed 42), 10 categories, all from the official metadata and the zip tables of contents ([MILESTONE2_PREP.md](MILESTONE2_PREP.md) §5.3).
