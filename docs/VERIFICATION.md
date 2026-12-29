# Verification checklist

Updated at the end of each milestone. PASS = the command was run and gave the evidence shown. FAIL = run, did not meet the requirement. NOT RUN = not executed yet; no result is claimed.

Test command (all rows "unittest"): `.venv/Scripts/python -m unittest discover -s tests -t . -v`. Last run: 29 December 2026, branch `milestone-1-base`, Windows 11, Python 3.12.10, torch 2.15.0+cpu, no GPU: **63 tests, 62 pass, 1 skipped** (`test_real_prediction_and_calibration` needs `MVTEC_AD_ROOT`).

## Milestone 0: audit

| Requirement | Chunk | Test or command | Evidence | Status |
|---|---|---|---|---|
| Compare existing code with the specification | 01–10 | [docs/AUDIT.md](AUDIT.md) | 12 done, 15 wrong, missing items per milestone; commit `909d8ee`, pushed to `origin/milestone-0-audit` | PASS |

## Milestone 1: base (protocol v2)

| Requirement | Chunk | Test or command | Evidence | Status |
|---|---|---|---|---|
| Conformal threshold = k-th **smallest** score, k = ⌈(n+1)(1−α)⌉ | 02, 07 | `tests.test_conformal.ReferenceTests.test_known_value` | 19 for n = 19, 96 for n = 100 at α = 5 % | PASS |
| Marginal FPR ≤ α | 02, 07 | `...ReferenceTests.test_false_positive_rate` | 20,000 lognormal draws, n ∈ {19, 20, 50, 9}, within 4 standard errors of the exact value | PASS |
| Too few calibration images refused, minimum reported | 02, 07 | `...test_refuses_too_few_images`, `EdgeCaseTests.test_error_carries_the_minimum` | `InsufficientCalibrationError(n=8, minimum=9)` at α = 10 % | PASS |
| p-value gives the same decision as the threshold | 07 | `...test_p_value_gives_same_decision` | 5,000 random cases | PASS |
| The reversed PDF formula is caught | 07 | scratch mutation: threshold replaced by the k-th **largest** score | 3 of 4 reference tests fail (`test_known_value`, `test_false_positive_rate` in 4 of 4 cases, `test_p_value_gives_same_decision`), as in chunk 07 | PASS |
| Ties never trigger an alarm | 02 | `EdgeCaseTests.test_ties_do_not_trigger_alarm` | 20 equal scores | PASS |
| Tolerance limit (95 % confidence) | 10 | `ToleranceTests` | minimum 29 images at α = 10 %, 59 at 5 %; FPR > α in ≤ 5 % of 4,000 draws | PASS |
| FPR and recall over 200 calibration draws | 05 | `DrawTests.test_mean_fpr_near_alpha` | mean, sd, 5th/95th percentiles, share of draws above α | PASS |
| Thresholds unchanged when test labels are shuffled | 06, 07 | `DrawTests.test_thresholds_ignore_test_labels` | identical thresholds | PASS |
| Four groups disjoint **by scene**, under every lighting | 04 | `tests.test_splits.SplitTests` | 40 scenes × 3 lightings; every scene in one group | PASS |
| Leak detected (scene in two groups) | 06, 07 | `SplitTests.test_leak_is_detected` | `LeakageError` | PASS |
| Allocations: equal total n, ≥ 9 calibration images, "calibration only" control present | user; 10 | `AllocationTests`, `ProtocolTests.test_frozen_values` | n ∈ {10, 20, 30, 50} | PASS |
| Correction and calibration disjoint in every draw | 02, 04 | `AllocationTests.test_draw_is_disjoint_and_inside_the_pool` | 4 allocations | PASS |
| Protocol config refuses rule violations | 02–10 | `ProtocolTests.test_rule_violations_are_refused` | draws < 200, wrong minimum, < 5 seeds, < 9 calibration images, missing control | PASS |
| Shift generator deterministic, level 0 = identity, parameters published | 04 | `tests.test_shifts.ShiftTests` | table in [PROTOCOL.md](PROTOCOL.md) §5 | PASS |
| v2 shifts identical to v1 pixels | — | scratch: `imaging.shift` (v1) vs `shifts.apply_shift`, 7 families × 4 levels × 3 image sizes | 0 differing pixels (first attempt differed by 1 grey level on `shade`, fixed) | PASS |
| Photometric shifts do not move pixels | 04 | `test_photometric_shifts_do_not_move_pixels` | brightness, gamma, temperature | PASS |
| Colour temperature refused on greyscale images | 04 | `test_temperature_refused_on_greyscale` | L and grey RGB images | PASS |
| B1 never tested on a family in its bank | 05, 10 | `LeaveOneFamilyOutTests` | v1 "mixed" bank on brightness is refused | PASS (rule only; no B1 run) |
| AUROC per lighting, ties, one-class error | 02, 07 | `tests.test_metrics.ImageMetricTests` | equal to scikit-learn on 20 cases with ties | PASS |
| FPR, recall, F1 floor on MVTec AD | 03, 05 | `test_operating_point_counts`, `test_flag_everything_and_nothing` | F1 = 0.843 when every image is flagged | PASS |
| AU-PRO at 0.30 and 0.05 | 05 | `PixelMetricTests.test_au_pro_matches_brute_force` | equal to a loop-over-thresholds reference, 15 cases × 2 limits, 1e-10 | PASS |
| AU-PRO v2 = v1 | — | scratch: `metrics.pixel_metrics` at commit 733f2c4 vs now | max difference 7.8e-16 on 30 random cases | PASS |
| Ranking vs calibration loss (balanced accuracy) | 03 | `test_ranking_and_calibration_losses` | pure shift: ranking loss 0, calibration loss 0.5 | PASS |
| Bootstrap over categories, Holm, drift index | 03, 05 | `StatisticsTests` | | PASS |
| Run record: commit, config hash, seed, image IDs, versions, hardware | 07 | `tests.test_runlog_config.RunRecordTests` | JSON record | PASS |
| Archived v1 results still reproduce after the refactor | — | `evaluate_pilot`, `summarize_categories`, `paired_tests`, `lighting_drift`, `grid_calibration_study` | all run; `git status results/` shows no change | PASS |
| B1 robustness claim withdrawn | 05, 10 | README l. 35, AVANCEMENT l. 31, report p. 6 | rows marked "diag." | PASS |
| CI green on GitHub for this branch | 07 | GitHub Actions `verify.yml` | not pushed yet | NOT RUN |

## Later milestones

| Requirement | Chunk | Status |
|---|---|---|
| Vanilla PatchCore, authors' setting, 1 % coreset: screw 96.4, pill 97.0, capsule 98.0 (mean ± 1, each ± 2) | 08 | NOT RUN (blocked: datasets, W3) |
| Pilot: ranking vs calibration loss, synthetic and real lighting | 03 | NOT RUN |
| B1 (leave one out), B2 a/b/c/mixed, B3, T1–T4 | 02, 05 | NOT RUN |
| Selection of allocation and B2 variant on VisA, then frozen | 04, user | NOT RUN |
| MVTec AD + shifts, M2AD, n ∈ {10, 20, 30, 50}, 200 draws | 05, 10 | NOT RUN |
| Reverse Distillation, ADShift, ablations | 05 | NOT RUN |
| p95 latency, bank size, bank construction time | 03, 05 | NOT RUN |
| FastAPI `/predict`, `/calibrate`, `/health`, `/metrics` (v2 rules) | 07 | NOT RUN |
| Streamlit dashboard, 6 pages | user | NOT RUN |
| Docker build (CPU torch) | 07 | NOT RUN |
| Pre-registration of hypotheses and main comparison, independent date | 06 | NOT RUN |
| Reproduction by the peer team | 08 | NOT RUN |
