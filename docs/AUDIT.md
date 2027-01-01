# Milestone 0: audit of the repository against docs/chunk01–10

Date: 2026-12-29 · Audited commit: `733f2c4` · Rule of precedence: chunk10 wins, then the latest chunk. B4 is out of scope.

Legend: ✅ done and matches the spec · ⚠️ done, but differs from the spec · ❌ wrong · ⬜ missing · NOT RUN

## 1. Evidence collected

| Check | Command | Result |
|---|---|---|
| Unit tests | `.venv/Scripts/python -m unittest discover -s tests -t . -v` | 8 tests, 7 pass, 1 skipped (needs `MVTEC_AD_ROOT`) |
| `cutoff()` vs chunk 07 reference tests | scratch script, 20,000 lognormal draws | Known values 19 and 96: correct. FPR n=19, α=5 %: 4.93 % (exact 5.00). n=50, α=10 %: 9.83 % (exact 9.80). n=9, α=10 %: 10.23 % (exact 10.00). **Too-small n returns `inf` instead of raising an error.** |
| README numbers vs saved CSV | recomputed from `results/multicategory/multicategory_summary.csv` | Mean F1 at 60 %: bottle 0.863 / 0.956, grid 0.853 / 0.273, transistor 0.890 / 0.927. They match the README: no invented number found. |
| B1 circularity | read `results/compact/metrics.csv` | B1 bank contains brightness level 2, and B1 is tested on `brightness_2`. See W1. |
| Environment | `.venv` | Python 3.12.10, torch 2.15.0+**cpu**, no CUDA, no `nvidia-smi`. mlflow, streamlit, pytest **not installed**. |
| Datasets on this machine | user folders, `~/.cache` | **None found** (no MVTec AD, VisA, M2AD, MVTec AD 2). No cached WideResNet-50 weights. |
| Authors' PatchCore code | `amazon-science/patchcore-inspection` (sampler.py, patchcore.py, run_patchcore.py, datasets/mvtec.py, README) | Resize 256 then centre crop 224; 3×3 patches by `Unfold`; 1024-d embeddings; coreset with a random 128-d projection and 10 starting points; image score = max patch distance, 1 neighbour; **no reweighting found in the files read**; test scores min-max normalised before AUROC. The README's WR50 command uses `-p 0.1` (10 %); there is no WR50 1 % command and no per-category table. |

## 2. Done and conforming (keep)

| # | Item | Where | Chunk |
|---|---|---|---|
| D1 | Conformal threshold = k-th **smallest** score, k = ⌈(n+1)(1−α)⌉, decision `score > threshold` | [calibration.py:10-14](../src/lightshift/calibration.py#L10-L14) | 02, 07 |
| D2 | Thresholds computed in our own code from raw scores; anomalib not used | `experiments/*.py` | 06 |
| D3 | B2 source statistics computed on **all** source patches, before the coreset | [validate_categories.py:34-38](../experiments/validate_categories.py#L34-L38) | 07 |
| D4 | Disjoint groups (source calibration, B2, B3, bank, test), split by original image **before** the shift, with an assertion | [validate_categories.py:21-27](../experiments/validate_categories.py#L21-L27) | 04 |
| D5 | Raw scores saved per image, with manifest of image IDs and seed | `results/multicategory/*/scores.csv`, `manifest.csv` | 06, 07 |
| D6 | AUROC computed separately for each lighting | `validate_categories.py`, `evaluate_pilot.py` | 02 |
| D7 | FPR and recall reported next to F1 | `comparison.csv` | 05 |
| D8 | B2c (CORAL) applied target → source | [calibration.py:83-85](../src/lightshift/calibration.py#L83-L85) | 02 |
| D9 | Shift parameters fixed in code (brightness, gamma, contrast, temperature, shade, blur, perspective) | [imaging.py:13-38](../src/lightshift/imaging.py#L13-L38) | 04 |
| D10 | `/predict` declared with plain `def` (runs in thread pool) | [service.py:101](../app/service.py#L101) | 07 |
| D11 | Failures reported honestly (grid collapses with B2+B3) | README, `recall_by_defect.csv` | 06 |
| D12 | CI workflow exists and needs no dataset | `.github/workflows/verify.yml` | 07, 08 |

## 3. Wrong (must be fixed)

| # | Problem | Where | Chunk | Fix |
|---|---|---|---|---|
| W1 | **B1 is tested on the shift family it was built with.** The "mixed" bank contains all 5 families at level 2, and is tested on them. The README claim "B1: F1 0.863 → 0.967 at 60 %" measures memory, not robustness. | [compact_study.py:65-72](../experiments/compact_study.py#L65-L72), README l.35 | 05, 10 #6 | Leave-one-family-out banks; withdraw the claim until rerun. |
| W2 | `cutoff()` returns `inf` when n is too small, so a method silently flags nothing (recall 0) | [calibration.py:14](../src/lightshift/calibration.py#L14) | 07 | Raise an error with the minimum n; API returns HTTP 422. |
| W3 | Our PatchCore differs from the authors' code: resize to 224×224 with no centre crop, 3×3 average pooling on 1,536 channels instead of 3×3 patches reduced to 1,024, 32-d projection with 1 start instead of 128-d with 10, bank built from **89** training images instead of all | [imaging.py:48-66](../src/lightshift/imaging.py#L48-L66), [calibration.py:33-48](../src/lightshift/calibration.py#L33-L48), [validate_categories.py:25](../experiments/validate_categories.py#L25) | 08, 09 | Milestone 2: use the authors' pipeline exactly, then verify against Table S1. |
| W4 | Hard-coded 209-image requirement: the script fails on toothbrush (60 training images, chunk 03), and the group sizes cannot change | [validate_categories.py:19](../experiments/validate_categories.py#L19) | 03, 06 | Group sizes from the config, checked per category. |
| W5 | F1 is the headline metric of the README and report; it has a floor of about 0.84 on MVTec AD | README tables | 03, 05 | Headline = FPR vs α and recall; F1 secondary. |
| W6 | Main α is 5 % with n = 20, and only one calibration draw per seed (except the grid study) | `validate_categories.py` | 05, 10 | α = 10 %, n_cal ≥ 9, 200 calibration draws. |
| W7 | Bootstrap resamples images inside one category, not categories | [summarize_categories.py:26-37](../experiments/summarize_categories.py#L26-L37) | 05 | Bootstrap over categories for overall results. |
| W8 | B1, B2, B3 tested on 3 categories chosen in advance (bottle, grid, transistor), with bottle saturated | README | 08, 09 | All 15 categories, fixed before the runs. |
| W9 | Temperature shift is allowed on greyscale categories (grid, screw, zipper) | [imaging.py:32-33](../src/lightshift/imaging.py#L32-L33) | 04 | Refuse or skip it on greyscale categories. |
| W10 | The multi-category pipeline only supports brightness | [imaging.py:96-97](../src/lightshift/imaging.py#L96-L97) | 04 | Use the shift generator for every family. |
| W11 | API profiles kept in a Python dict: lost at restart, wrong with several workers; `/calibrate` demands exactly 20 + 20 images, has no human confirmation, no versioned record | [service.py:23,127-143](../app/service.py#L127-L143) | 07 | Rewrite in milestone 6. |
| W12 | `/predict` takes a synthetic `factor`, not product + lighting; returns no `p_value` and no `calibration_id` | [service.py:27-30,101-124](../app/service.py#L101-L124) | 07 | Rewrite in milestone 6. |
| W13 | Dockerfile installs the default (GPU) torch build | Dockerfile, requirements.txt | 07 | CPU wheel index for Docker. |
| W14 | CORAL regularisation is only 1e-5·I for 1,536 channels from 20 images | [calibration.py:68](../src/lightshift/calibration.py#L68) | 02 | Shrinkage chosen on VisA. |
| W15 | Hyperparameters were not tuned on VisA, and no main comparison was fixed before the runs | whole repo | 04, 05, 08 | Milestones 4–5. |

## 4. Missing

| Milestone | Missing item | Chunk |
|---|---|---|
| 1 | `conformal.py` with `min_calibration_size`, `p_value`, `is_defect`, error for small n, and the chunk 07 tests | 07 |
| 1 | Generic split module: four disjoint groups (bank, correction, calibration, test) by scene / original image, from a config | 04, 10 |
| 1 | Leakage tests: no shared scene ID; thresholds unchanged when test labels are removed | 06, 07 |
| 1 | Image metrics module (AUROC per lighting, FPR, recall, balanced accuracy, AP with defect rate); AU-PRO at **0.05** (only 0.30 exists); edge cases (one class, equal scores) | 03, 05, 07 |
| 1 | Run log: git commit, config, seed, image IDs per group, raw scores | 07 |
| 2 | Vanilla PatchCore with the authors' settings at 1 % coreset; check screw 96.4, pill 97.0, capsule 98.0 | 08 |
| 3 | Pilot: ranking loss vs calibration loss in balanced accuracy, synthetic **and** real lighting; drift defined as mean over channels of \|μt − μs\|/σs per layer, ρ per severity | 03 |
| 4 | B2 "mixed" source+target variant; T1 (bank from target images), T2 (source bank + target patches), T3 (grey-world / histogram matching), T4 (mean + 3 std) | 03, 05 |
| 5 | VisA dev set; M2AD loader; budget grid n ∈ {10, 20, 30, 50} with several correction/calibration splits; 200 calibration draws; Reverse Distillation; ADShift; contamination ablation; drift-after-calibration curve; tolerance limit (optional) | 04, 05, 06, 10 |
| 5 | Bank construction time; p95 latency for every method (only in `pixel_benchmark.py` today) | 03, 05 |
| 6 | Streamlit dashboard (6 pages, French, reads result files only); heat map labelled "indicative"; drift alarm (Mann-Whitney) that asks for a human check | 07 |
| Final | VERIFICATION.md, RESULTS.md (French, with AI-use log), LICENSE, pinned versions incl. mlflow/streamlit/pytest, CI on tiny fake images end to end | 07, 10 |
| Admin | Pre-registration of hypotheses and main comparison on OSF/Zenodo or by email to the supervisor | 06, 07 |

## 5. Existing claims to relabel (not deleted, marked as old protocol)

- **B1 result** (README l.35, report): circular, see W1.
- **"Résultat vérifié"** column in the README: the numbers match the CSVs, but they come from the old protocol (α = 5 %, 3 categories, F1, 1 calibration draw, non-authors' PatchCore).
- **Report PDF** (`docs/Rapport_LightShift_PatchCore.pdf`): generated by `make_report.py` from the same CSVs, so it carries the same limits. I did not read the PDF page by page.
- **`artifacts/models/*.npy`**: features derived from MVTec AD images (CC BY-NC-SA 4.0). Check with the supervisor that they may stay in a public repository.

## 6. Blockers that need the user

1. **Dataset paths.** No dataset is on this machine. Needed: MVTec AD (4.9 GB), VisA, M2AD (subset: one view, 3–5 categories), optionally MVTec AD 2.
2. **Hardware.** This machine has CPU only. Chunk 09: PatchCore at 1 % coreset is feasible on CPU (~3 h per full pass); RD and ADShift need a GPU (Kaggle).
3. **Main comparison**, to fix before any run (chunk 05). Proposal: best correction/calibration split vs "all n images to calibration (B3 only)", at α = 10 %, on M2AD.
4. **Pushing to GitHub**: commits stay local until you say so.

## 7. Status after milestone 1 (branch `milestone-1-base`)

| Finding | Status | Where |
|---|---|---|
| W1 B1 circularity | **Claim withdrawn** in README, AVANCEMENT and report p. 6 (rows marked "diag."). Code rule added: `shifts.check_unseen` refuses a bank that contains the tested family. B1 itself is re-run at milestone 4. | `src/lightshift/shifts.py`, `tests/test_shifts.py` |
| W2 `cutoff()` returns inf | **Fixed for new code:** `conformal.conformal_threshold` raises `InsufficientCalibrationError` (carries n, α, minimum). `cutoff()` is kept, marked legacy, only to recompute archived v1 results. | `src/lightshift/conformal.py`, `src/lightshift/calibration.py` |
| W5 F1 as headline | Protocol fixed: FPR and recall primary (docs/PROTOCOL.md, P9). README tables are rewritten when v2 results exist. | `docs/PROTOCOL.md` |
| W6 α = 5 %, one draw | Protocol fixed: α = 10 %, 200 draws, ≥ 9 calibration images; `conformal.calibration_draws`. | `configs/protocol.toml` |
| W7 bootstrap over images | `metrics.bootstrap_ci` resamples the given units (categories). | `src/lightshift/metrics.py` |
| W9 temperature on greyscale | Refused by `shifts.apply_shift`. | `src/lightshift/shifts.py` |
| W10 brightness only | `shifts.apply_shift` handles every family; the feature pipeline is rewritten at milestone 2. | |
| W3, W4, W8, W11–W15 | Open: milestones 2, 4, 5, 6. | |

## 8. Status during milestone 2 preparation (branch `milestone-2-prep`)

| Finding | Status | Where |
|---|---|---|
| W3 PatchCore differs from the authors' | **Reconciled in a new module**, checked stage by stage against the authors' code (commit `fcaa92f`): identical tensors, embeddings and coreset; scores equal to 5e-7 relative. The old pipeline is kept only for the archived v1 results. Closed only when the reproduction gate passes on MVTec AD (NOT RUN). | `src/lightshift/patchcore.py`, `docs/MILESTONE2_PREP.md` §3 |
| W4, W8, W11–W15 | Open: milestones 4, 5, 6. | |

## 9. Status on 1 January 2027

Sections 1 to 8 are kept as written on 29 December 2026. What has changed since:

| Finding | Status |
|---|---|
| W3 PatchCore differs from the authors' | The gate **ran** on 29 December: PASS under the internal rule (± 2 each, ± 1 mean); the PDF's ± 1 is not met for screw (−1.09). On real images our scores still differ from the authors' command line ([MILESTONE2_DIAGNOSTIC_SCREW.md](archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md)) |
| W11, W12 API | Rewritten as API v2 (versioned calibrations, several workers, HTTP 422). Mock model by default; real WRN50 on `pcb1`, exploratory |
| W13 Docker uses the GPU build | `docker/api.Dockerfile` uses the CPU wheels; **never built** |
| W4, W8, W14, W15 | Still open: they need the VisA selection and the real runs |
| Missing items of §4 | B2 mixed and T1–T4: coded and tested on synthetic data. Reverse Distillation, ADShift and the six-page dashboard: not implemented |

Current list: [TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md).
