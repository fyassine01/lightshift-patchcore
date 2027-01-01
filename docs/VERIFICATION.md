# Verification checklist

Updated at the end of each milestone. Line numbers that the Milestone 3 plan quotes from this file refer to commit `85a41e4`. PASS = the command was run and gave the evidence shown. FAIL = run, did not meet the requirement. NOT RUN = not executed yet; no result is claimed.

Test command (all rows "unittest"): `.venv/Scripts/python -m unittest discover -s tests -t . -v`. **Last run: 1 January 2027, 12:34–12:38 UTC, uncommitted tree on `85a41e4`: 447 tests, 444 pass, 0 fail, 3 skipped** (all 25 modules, in two batches of two groups; see the last section).

PASS in this file means that a command gave the evidence shown. It does not mean that a requirement of the project PDF is complete: for that, see [TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md).

History. Run of 29 December 2026, after the gate run at `9a32bee`, branch `milestone-2-prep`, Windows 11, Python 3.12.10, torch 2.15.0+cpu, no GPU: **121 tests, 119 pass, 2 skipped** (`test_real_prediction_and_calibration` needs `MVTEC_AD_ROOT`; `ReferenceEquivalenceTests` needs `LIGHTSHIFT_PATCHCORE_REF`, and passes when it is set). With `MVTEC_AD_ROOT` set to the installed MVTec AD: **121 tests, 120 pass, 1 skipped** (the reference clone). Earlier: 110 at `9cfb034`, 106 at `be70117`, 99 at `7442aaf`, 72 at `cf31bf6`, 73 at the freeze `5152ec1`, 63 at `57bb192`.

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
| CI green on GitHub, commit `57bb192` | 07 | GitHub Actions `verify.yml`, [run 52536719071](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52536719071) | job `test` success, 14:02:34–14:05:19 UTC; 6 steps success: checkout, setup-python 3.12, pip install (85 s), editable install, unittest (13 s), v1 scripts + report (28 s). Per-test log lines not retrieved: the logs endpoint needs a GitHub token | PASS |

## Milestone 1 review refinements (protocol v2.1)

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| α = 10 %, n = 20 primary, minimum 9 calibration images, equal total budget | review 4 | `tests.test_reliability.ProtocolReviewTests.test_review_decisions`, `test_main_comparison_must_use_primary_budget` | config values checked; main comparison at another budget refused | PASS |
| Marginal (B3) and 95 % tolerance (B3-tol) guarantees kept separate | review 4; chunk 10 | same test; [PROTOCOL.md](PROTOCOL.md) §2.1 | two fields, two methods | PASS |
| α + 0.02 is an engineering acceptance margin, not a guarantee | review 4 | same test | `[acceptance]` section, wording checked | PASS |
| Specimen-level, dependence-aware intervals | review 4 | `ClusterBootstrapTests` | 60 specimens × 5 identical images: specimen interval ≈ one-image-per-specimen interval (± 0.03); image resampling < 0.7 × that width | PASS |
| Exact FPR interval and LOW SAMPLE flag | review 4; chunk 04 | `FprReliabilityTests` | zero-alarm bounds 22.1 / 8.9 / 5.0 / 0.7 % as in chunk 04; 865 units needed at α = 10 %, margin 0.02; 30 units flagged | PASS |
| VisA selection frozen before M2AD | review 5 | `test_evaluation_refused_before_visa_selection` | `SelectionNotFrozenError` while [selection] is empty; frozen split with < 9 calibration images refused | PASS |
| M2AD named a custom single-view cross-illumination protocol, not M2AD-Invariant | review 6 | `test_review_decisions`; [PROTOCOL.md](PROTOCOL.md) §3 | | PASS |
| CI green on GitHub, commit `cf31bf6` (protocol v2.1) | 07 | GitHub Actions `verify.yml`, [run 52537990600](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52537990600) | job `test` success, 14:09:37–14:11:57 UTC; all 6 steps success (unittest step 10 s, v1 scripts + report 24 s). Per-test log lines not retrieved (token needed) | PASS |

## Later milestones

Updated on 1 January 2027. "Real" means a run on benchmark images under the frozen protocol.

| Requirement | Chunk | Status |
|---|---|---|
| Vanilla PatchCore, authors' setting, 1 % coreset: screw 96.4, pill 97.0, capsule 98.0 (mean ± 1, each ± 2) | 08 | PASS (frozen rule) at `9a32bee`: 95.31 / 97.41 / 97.69, mean gap −0.33. **PDF rule (± 1 each): not met**, screw is outside by 0.09. Written supervisor approval of the ± 2 rule: NOT VERIFIED. See "Milestone 2 gate" below |
| Pilot: ranking vs calibration loss, synthetic and real lighting | 03 | Code tested on synthetic images. Real: NOT RUN (BLOCKED by D16, D19; no real-lighting data) |
| B1 (leave one out), B2 a/b/c/mixed, B3, T1–T4 | 02, 05 | Code tested on synthetic images. Real: NOT RUN |
| Selection of allocation and B2 variant on VisA, then frozen | 04, user | NOT RUN |
| MVTec AD + shifts, M2AD, n ∈ {10, 20, 30, 50}, 200 draws | 05, 10 | NOT RUN |
| Reverse Distillation, ADShift | 05 | NOT IMPLEMENTED. v1 has simplified versions of two other comparators, outside the protocol |
| Ablations: n for B2/B3, B2 variants | 05 | Synthetic runs done. Real: NOT RUN |
| Ablations: layers, coreset sizes, one B1 family at a time | 05 | Not in the study design. v1 has limited runs on bottle, outside the protocol |
| p95 latency, bank size, bank construction time | 03, 05 | Toy backbone only. WRN50: NOT RUN |
| FastAPI `/predict`, `/calibrate`, `/health`, `/metrics` (v2 rules) | 07 | PASS locally with a mock model on synthetic images |
| Streamlit dashboard, 6 pages | user | NOT RUN |
| Docker build (CPU torch) | 07 | NOT RUN (image never built) |
| Pre-registration of hypotheses and main comparison, independent date | 06 | NOT RUN |
| Reproduction by the peer team | 08 | NOT RUN |

## Protocol freeze (end of milestone 1)

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Protocol v2.1 frozen, hash recorded | review | `tests.test_reliability.ProtocolReviewTests.test_frozen_protocol_matches_its_lock` | `status = "frozen"`; SHA-256 `2b07012e3768b91d733f9f586c8fd739b267feedd20ea71ceb1c05b6381e9588` in `configs/protocol.lock.json`; an edited alpha is refused | PASS |
| VisA selection stored outside the frozen file, tied to the protocol hash | review 5 | `test_evaluation_refused_before_visa_selection` | missing, incomplete, < 9 calibration images and other-protocol records refused | PASS |
| Freeze commit identified | review | git tag `protocol-v2.1-frozen` | base `9a34db2` | PASS |
| CI green on GitHub, freeze commit `5152ec1` | 07 | GitHub Actions `verify.yml`, [run 52540690703](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52540690703) | job `test` success, 14:24:36–14:26:57 UTC; all 6 steps success | PASS |

## Milestone 2 preparation (no full run)

Details: [MILESTONE2_PREP.md](MILESTONE2_PREP.md).

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Pretrained weights prepared and hash-checked | user (M2 prep) | `lightshift.patchcore.verify_weights()`; `test_weights_hash_is_checked` | WRN50 IMAGENET1K_V1, 138,223,492 bytes, SHA-256 `95faca4d…50b8`; a wrong file is refused | PASS |
| PatchCore reconciled with the authors' code (W3) | 08; user | `experiments/check_patchcore_reference.py` against commit `fcaa92f`; `tests.test_patchcore` (13) | image tensors, layer features, embeddings, bank: max difference 0.0; coreset indices identical in order at 1 % and 10 %; scores ≤ 5e-7 and maps ≤ 7.5e-7 relative (faiss vs torch) — [check.json](../results/patchcore_reference/check.json) | PASS |
| Reproduction targets read from the paper itself | 08 | `pdftotext -raw` / `-table`, arXiv 2106.08265v2 p. 15 (PDF SHA-256 `371ef238…cddd`); `ReproductionConfigTests` | Table S1 PatchCore-1: screw 96.4, pill 97.0, capsule 98.0; all 15 values equal the earlier summary; rows consistent with their averages | PASS |
| Gate rule implemented | user | `GateTests` (4) | exact targets PASS; one category off by 2.5 FAIL; all −1.5 (mean gap) FAIL; missing category NOT RUN | PASS |
| M2AD naming: specimen, view, illumination | user (M2 prep) | `experiments/inspect_m2ad_metadata.py` on the official `meta_unsupervised.json` (SHA-256 `272357f1…e584`); `test_m2ad_summary_matches_config` | `<Cat>/<Good or NG>/<specimen>/A<view>_I<ill>.png`; 12 views, 10 illuminations; all 119,760 records agree with their fields — [summary.json](../results/m2ad_metadata/summary.json) | PASS |
| M2AD official training split | user (M2 prep) | same | 60 % of normal specimens to train (30 per category, Dice 29); train/test disjoint by specimen; train normal only. Metadata: 998 specimens, 119,760 images vs 999 / 119,880 in the paper (Dice `033` absent; Holder 49 defective) | PASS (gap recorded) |
| VisA official split | user (M2 prep) | count of `split_csv/1cls.csv` (SHA-256 `a48557e6…2995`); `test_visa_counts_add_up_to_the_split_csv_totals` | 8,659 / 962 / 1,200; per-object counts in `configs/datasets.toml` | PASS |
| MVTec AD official split | user (M2 prep) | reference `MVTecDataset` code | folder split (train/good, test/<type>, ground_truth). Per-category counts: no primary source readable today | NOT VERIFIED |
| Dataset verifier | user (M2 prep) | `experiments/verify_datasets.py`; `VerifierTests` (4) | fake MVTec, VisA and M2AD folders: missing masks, missing files and a wrong split hash are reported; no root → NOT RUN. **Superseded**: this verifier said PASS for a copy missing 12 of 15 MVTec categories (see the dataset-readiness section) | PASS, with a defect fixed later |
| Datasets present on this machine | — | `verify_datasets.py` for mvtec_ad, visa and m2ad | see the VisA row of the review section; MVTec AD and M2AD not downloaded | NOT RUN (MVTec AD, M2AD) |
| CI green on GitHub, commit `7442aaf` (milestone 2 preparation) | 07 | GitHub Actions `verify.yml`, [run 52545276940](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52545276940) | job `test` success, 14:49:28–14:51:38 UTC; all 6 steps success | PASS |

## Milestone 2 preparation review (CPU, storage, protocol v2.2 proposal)

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Gate runner: authors' configuration, categories one after another, runtime, peak RAM, environment, commit, raw scores | review | `experiments/reproduce_patchcore.py`; `ReproductionRunnerTests` (2) | fake data, random weights: `scores.csv` with image IDs, `record.json` with commit, config hash, image IDs, runtimes, peak RAM; random weights never give a verdict; missing root → NOT RUN | PASS |
| Peak RAM measurement | review | `peak_rss_bytes()` | a 200 MB allocation raises the peak by 200.0 MB | PASS |
| PatchCore gate on MVTec AD: screw, pill, capsule | 08; review | `python experiments/reproduce_patchcore.py` | at the time: `C:\datasets\LightShift-PatchCore\MVTec-AD` not found. **Superseded** by the "Milestone 2 gate" section | NOT RUN (then); PASS later |
| M2AD 998 vs 999 specimens resolved | review | `experiments/list_m2ad_archives.py`; `test_release_listing_matches_metadata` | 10 zip tables of contents (HTTP range requests) = metadata, 998 specimens, 119,760 images; paper counts consistent with one missing defective specimen — [archive_listing.json](../results/m2ad_metadata/archive_listing.json) | PASS |
| View 000 and illumination 01 confirmed in the metadata | review | `test_view_and_illuminations_exist_in_the_metadata` | all specimens have `A000_I01`; 31–50 visible defective specimens per category in view 000 | PASS |
| Protocol v2.2 prepared for review, v2.1 still frozen | review | `ProtocolV22ProposalTests` (5) | `status = "proposed"`; v2.1 hash check passes; n = 20 valid in all 10 categories under the proposed minimums; n = 30 and 50 NOT RUN | PASS |
| VisA downloaded to the approved path and verified | review | `python experiments/verify_datasets.py visa` | archive 1,929,840,640 bytes, SHA-256 `2eb8690c…f362`; split CSV hash equal to the GitHub copy; all listed files present; 12 per-object counts match — [visa_check.json](../results/datasets/visa_check.json) | PASS |
| CI green on GitHub, commit `be70117` | 07 | GitHub Actions `verify.yml`, [run 52549194365](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52549194365) | job `test` success, 15:10:51–15:12:59 UTC; all 6 steps success | PASS |

## Protocol v2.2 (M2AD review, with amendments)

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| v2.1 frozen and unchanged | review 1, 11 | `test_v22_frozen_and_v21_unchanged`; `test_frozen_protocol_matches_its_lock`; `sha256sum` of `configs/protocol.toml` and `protocol.lock.json` before and after | files byte-identical; v2.1 hash `2b07012e…9588`; tag `protocol-v2.1-frozen` kept | PASS |
| v2.2 machine-readable config, new lock | review 11 | `configs/protocol_v2.2.toml`, `configs/protocol_v2.2.lock.json`; `check_frozen` | hash `a39069a0…1a5c`; an edited value is refused | PASS |
| v2.2 changes no v2.1 value | review 1 | `check_v21_preserved`; `test_a_changed_v21_value_is_refused` | only the `[m2ad]` table is added | PASS |
| Amendments 1–10 encoded and checked | review 1–10 | `config.check_m2ad`; `test_review_amendments` | view 000, illumination 01 "index only"; metric names; invisible never in FPR; minimums 5 / 9 / n + 10 / 5; n = 20 main, 10 exploratory; LOW SAMPLE wording; inference label; "not M2AD-Invariant". Weakened minimums or another main budget are refused | PASS |
| Populations and recalls implemented | review 2–5, 8 | `lightshift.m2ad`; `M2ADPopulationTests` (2) | fake records: FPR 0.25 with exact interval and LOW SAMPLE; visible recall 0.5; release flag 0.0; end-to-end recall 1/3 (invisible defect counted as a miss even when flagged); no FPR-control claim | PASS |
| Budget cells | review 6, 7 | `test_budget_cells` | n = 10 and 20 valid in all 10 categories; n = 30 and 50 NOT RUN | PASS |
| M2AD experiments blocked | review 12 | `require_m2ad_unblocked`; `test_m2ad_experiments_are_blocked` | refused: no gate file, gate NOT RUN, random weights, VisA selection missing; refused for the repository today | PASS |
| Authors contacted for detectability files | review 3 | [M2AD_AUTHOR_REQUEST.md](M2AD_AUTHOR_REQUEST.md) | draft written; sending is for the team | NOT RUN |
| CPU gate on screw, pill, capsule | review | `python experiments/reproduce_patchcore.py` | at the time: MVTec AD not at the approved path. **Superseded** by the "Milestone 2 gate" section | NOT RUN (then); PASS later |
| CI green on GitHub, v2.2 freeze commit `9cfb034` | 07 | GitHub Actions `verify.yml`, [run 52552307142](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52552307142) | job `test` success, 15:26:59–15:29:42 UTC; all 6 steps success | PASS |

## Dataset readiness (verifier status fix, no gate run)

Defect: `verify_datasets.py mvtec_ad` on a copy with only bottle, carpet and hazelnut said **PASS**. Cause: (1) a missing category was never counted as a problem; (2) the status was just "FAIL if any problem, else PASS"; (3) the totals check ran only when all 15 categories were present, so it was skipped. Fix: five statuses, decided by `readiness()` in the verifier, and the gate runner now requires FULL_PASS or GATE_PASS.

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| FULL_PASS: complete dataset validated | user | `ReadinessTests`; `VerifierTests` | fake MVTec with all 15 categories → FULL_PASS when its own totals are checked (45 / 30), FAIL against the paper totals 5,354 / 1,725; fake VisA with every object of its split CSV → FULL_PASS | PASS |
| GATE_PASS: screw, pill and capsule each validated, others missing | user | `ReadinessTests` | fake MVTec with screw, pill, capsule and bottle → GATE_PASS; `gate_categories` all valid | PASS |
| PARTIAL: valid subset, required categories missing | user | `ReadinessTests` | bottle, carpet, hazelnut only → PARTIAL (was PASS before the fix), gate categories MISSING; screw and pill only → PARTIAL; VisA with one split object absent → PARTIAL | PASS |
| FAIL: corrupt or inconsistent dataset | user | `ReadinessTests`; `VerifierTests` | missing mask (gate category marked invalid), empty train/good in a non-gate category, empty test/good, empty defect folder, no defect type, VisA image listed but missing, wrong split hash → FAIL; exit code 1 only on FAIL | PASS |
| NOT RUN: dataset unavailable | user | `ReadinessTests` | no root configured, root missing, MVTec root with no category, VisA root with no split CSV → NOT RUN | PASS |
| Gate runner refuses unready data | user | `ReproductionRunnerTests` | screw only → every category NOT RUN, reason "dataset readiness PARTIAL"; after adding pill and capsule → GATE_PASS and the run proceeds (random weights, fake data) | PASS |
| MVTec AD at the approved path | user | `python experiments/verify_datasets.py mvtec_ad` | at the time: not found. **Superseded**: FULL_PASS at `9a32bee` (see "Milestone 2 gate") | NOT RUN (then); FULL_PASS later |
| Copy in another project (bottle, carpet, hazelnut) | user | same, with `--root` | PARTIAL; screw, pill, capsule MISSING. Not used, by instruction; no report kept | PARTIAL (not used) |
| VisA at the approved path | user | `python experiments/verify_datasets.py visa` | FULL_PASS, 0 missing files, no problems — [visa_check.json](../results/datasets/visa_check.json) | PASS (FULL_PASS) |
| M2AD | user | `python experiments/verify_datasets.py m2ad` | no root configured (not downloaded; not allowed on C:) | NOT RUN |
| Frozen protocols and main unchanged | user | `git diff protocol-v2.1-frozen HEAD` and `protocol-v2.2-frozen HEAD` on the protocol files; `git rev-parse main` | no difference; main still `733f2c4` | PASS |
| Gate not run | user | — | at the time: `reproduce_patchcore.py` not invoked. **Superseded**: run on 29 December 2026 with authorization | NOT RUN (then, by instruction) |
| CI green on GitHub, readiness fix commit `0c44d6d` | 07 | GitHub Actions `verify.yml`, [run 52558304485](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52558304485) | run success, 15:58:56–16:01:45 UTC | PASS |

## Milestone 2 gate (MVTec AD installed, gate run)

Details: [MILESTONE2_FINAL_REPORT.md](MILESTONE2_FINAL_REPORT.md). Gate run on 29 December 2026, 16:55:30–17:07:31, at commit `9a32bee` (`dirty: false`), on the CPU (Ryzen 5 PRO 5650U, 12 threads), after an explicit authorization.

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Official MVTec AD installed at the approved path | user | `xz -dc … \| tar -t` before extraction; file count after | archive 5,264,982,680 bytes, SHA-256 `cf4313b1…cd3d`; full decompression with no error; 15 categories directly under `MVTec-AD`; 6,644 files = archive. Licence accepted by a team member personally | PASS |
| Dataset readiness | user | `python experiments/verify_datasets.py mvtec_ad --out results/datasets/mvtec_ad_check.json` | FULL_PASS: 15/15 valid, 5,354 / 1,725 = paper, no problem — [mvtec_ad_check.json](../results/datasets/mvtec_ad_check.json) | PASS (FULL_PASS) |
| Every image decodes | user | one-off Pillow decode of every PNG (the verifier opens none) | 6,612 decoded, 0 failures. No regression test for decoding | PASS (not automated) |
| Gate, frozen rule (each ± 2, mean ± 1) | 08 | `python experiments/reproduce_patchcore.py` | screw 95.3064 (−1.09), pill 97.4086 (+0.41), capsule 97.6865 (−0.31); mean gap −0.3328 — [gate.json](../results/reproduction/gate.json) | PASS |
| Subject GO/NO-GO 1 (± 1 per category) | subject PDF | same numbers | screw −1.09 is outside ± 1 by 0.09; pill and capsule within | FAIL (screw), reported for the reviewer |
| AUROC recomputed from raw scores | user | `sklearn.metrics.roc_auc_score` on each `scores.csv` | equal to the recorded values to 4 decimals; image IDs unique and equal to `record.json` | PASS |
| Pixel AUROC and AU-PRO@0.30 recorded | 08 | same run | pixel 99.27 / 97.43 / 98.90; AU-PRO 95.21 / 94.11 / 92.99 (secondary, no gate) | recorded |
| Raw evidence kept | user | files listed in the report §5 | `scores.csv` and `record.json` per category, `gate.json`, previous NOT RUN record in `results/reproduction/history/`, memory samples in `results/reproduction/monitoring/` | PASS |
| Runtime, peak RAM, bank size | review | `record.json`; external 5-second sampler | totals 290.2 / 219.1 / 169.8 s; peak working set 2,898 / 2,460 / 2,138 MB; peak committed 3,859 / 3,383 / 3,062 MB; bank 2,508 / 2,093 / 1,716. Memory pressure during screw (1.6 GB free): runtimes may include paging | recorded |
| Same configuration and hardware in every record | user | read the three `record.json` | config SHA-256 `b1db5784…` and seed 0 in all three; weights `95faca4d…`; reference commit `fcaa92f`; same versions and CPU | PASS |
| Frozen protocols, code and main unchanged | user | `git diff protocol-v2.2-frozen HEAD` on the protocol files; `git diff 9a854b8 HEAD -- src experiments configs`; `git rev-parse main` | no difference; main `733f2c4` | PASS |
| Regression suite after the gate | 07 | unittest, with and without `MVTEC_AD_ROOT` | 121 OK (2 skipped); 121 OK (1 skipped) | PASS |
| CI green on GitHub, gate results commit `9122dec` | 07 | GitHub Actions `verify.yml`, [run 52572642307](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52572642307) | run success, 17:15:32–17:18:10 UTC | PASS |
| Review of the gate | review | — | frozen gate accepted as PASS (29 December 2026); screw's ± 1 discrepancy left open for the teacher — [MILESTONE2_HANDOVER.md](MILESTONE2_HANDOVER.md) | PASS (frozen rule); ± 1 question open |
| Authors' code on real screw images | review | proposed in the handover §4 | separate diagnostic; cannot change the gate. **Superseded**: run on 29 December 2026, next section | NOT RUN (then); recorded later |
| Competing methods, B1–B3, M2AD images | review | — | not run | NOT RUN (by rule) |

## Milestone 2 diagnostic: the authors' code on screw (separate from the gate)

Details: [MILESTONE2_DIAGNOSTIC_SCREW.md](archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md). Branch `milestone-2-diagnostic`, from `d748074`; run at `95621c1`, clean tree, on 29 December 2026, with authorization. **The gate rows above are unchanged.**

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Reference cloned at the exact commit, licence kept, source unmodified | user | `git rev-parse HEAD`; `git status --porcelain` before and after | `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`, clean before and after (`PYTHONDONTWRITEBYTECODE=1`); Apache-2.0 `LICENSE` present | PASS |
| Settings checked in the reference code before the run | user | reading `run_patchcore.py`, `backbones.py`, `patchcore.py`, `common.py`, `sampler.py`, `datasets/mvtec.py`, `metrics.py` | WR50 IMAGENET1K_V1 (`95faca4d…`), layer2 + layer3, 1 % approximate greedy coreset, seed 0, 256 / 224; k = 1 always (the CLI value never reaches `load()`) | PASS |
| `timm` use | user | `grep -rn timm` in the clone | only `import timm` and eval strings of other backbones; never on the `wideresnet50` path; empty placeholder used | PASS |
| Authors' command line on screw | user | `python experiments/diagnose_screw_reference.py --reference <clone>` | **97.3970** (ours 95.3064, paper 96.4); same 160 images, order and labels; first attempt stopped in argument parsing, nothing computed — [summary.json](../results/diagnostics/screw_reference/summary.json) | recorded |
| Raw per-image scores kept | user | `scores.csv` | authors' raw squared L2, its √, normalised score, our gate score (squared L2), per image ID | PASS |
| Our implementation equal to the authors' command line on real data | 08 | comparison of the two `scores.csv` | **no**: Spearman 0.930; squared L2 vs squared L2, ratio authors / ours median 0.927 on good images (5–95 %: 0.798–1.052) and 0.976 on defective images (0.852–1.088); largest difference 28.4 % of that image's score; relative to the largest score 0.187, against 5.0e-7 in the synthetic check (`check.json`, same measure). Spread on both sides of 1, so not a common rescaling. *Erratum:* the first version said "about 0.56–0.65 × ours", from √(squared L2) / squared L2 (a unit mismatch); see the report's erratum. This qualifies the "PatchCore reconciled with the authors' code (W3)" row above: that check passed the reference an `eval()` backbone | FAIL (finding) |
| BatchNorm side effect in the reference code (observed; not shown to explain the AUROC gap) | user | `python experiments/check_reference_batchnorm.py --reference <clone>` | the backbone is in training mode after `load`; `feature_dimensions()` (one all-ones forward pass in `PatchCore.load()`) changes 43 of 53 BatchNorm layers (bn1 … layer3.5.bn3, none in layer4). Largest relative change in running variance per layer: 130 % (`layer1.1.bn1`, largest); downsample layers 107 % (`layer1.0`), 104 % (`layer2.0`), 29 % (`layer3.0`); 6.9 % at `layer3.5.bn3` — [batchnorm_check.json](../results/diagnostics/screw_reference/batchnorm_check.json). Whether it explains the +2.09 gap, in full or in part, is **not tested**. *Erratum:* row first named "Cause in the reference code" | PASS (side effect observed at code level); explanation of the gap NOT RUN |
| Runtime and memory | user | `summary.json`; 5-second sampler | 310 s; main process peak working set 4.02 GB, committed 6.32 GB; 16 loader workers about 0.29 GB each | recorded |
| Gate, protocols, targets, main | user | `git diff d748074 HEAD -- results/reproduction configs docs/PROTOCOL.md`; `git rev-parse main` | no change; main `733f2c4`; `milestone-2-prep` at `d748074` | PASS |
| CI green on GitHub, diagnostic commit `c669d45` | 07 | GitHub Actions `verify.yml`, [run 52581789484](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52581789484) | run success | PASS |
| Erratum after the read-only audit (documentation only) | audit | values recomputed from the committed `scores.csv` and `batchnorm_check.json`; `git diff` limited to `docs/` | unit mismatch in the score ratios corrected; unsupported conclusion ("steady factor", "features differ") withdrawn; BatchNorm magnitudes completed; side effect separated from an explanation of the gap. AUROC values and Spearman 0.930 unchanged. No file under `results/` or `configs/` changed; nothing re-run | PASS |

## Milestone 3 Stage 4 and Milestone 4 code (synthetic only, not committed)

30 December 2026, branch `milestone-3-pilot`, HEAD `85a41e4`, **working tree not committed**. Status and
GO/NO-GO: [MILESTONE3_4_STATUS.md](archives/jalons/MILESTONE3_4_STATUS.md). Stage 4: [MILESTONE3_STAGE4_REPORT.md](archives/jalons/MILESTONE3_STAGE4_REPORT.md).
Every row ran on synthetic images or arrays. Every step from 16:18 UTC ran under the benchmark-access audit hook,
which recorded **0 protected-path events**. The evidence is archived outside Git; the locations are in
[EVIDENCE_ARCHIVE.md](archives/jalons/EVIDENCE_ARCHIVE.md). The logs of the demo, server-test and study steps after 16:42 UTC were archived on
1 January 2027 only.

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Plan revision 7 and frozen protocols unchanged | user | SHA-256 of the plan; `runlog.config_hash` against both lock files; `git diff --quiet HEAD` on the protocols, `results/` and the plan | plan `5c6416df…1dda`; v2.1 `2b07012e…` MATCH; v2.2 `a39069a0…` MATCH; no difference | PASS |
| Stage 4 software checks (AU-PRO acceleration, bootstrap timing, WRN50 workload) | plan §17 | `experiments/m3_aupro_validation.py`, `m3_bootstrap_timing.py`, `m3_synthetic_resource_test.py` | largest error 2.97e-4; 154.9 s per 1,000 resamples; chewinggum workload exit 0 (Run 2, **not under the audit hook**) | PASS |
| Stage 4 resource checks (D12, R6) | plan D12, R6 | Run 2 sampler; free-disk reading | D12 5.65 GB needed, 4.36 GB available; R6 7.08 GB needed, 3.47 GB free after Run 2, 1.54 GB at 17:15 UTC (drop not attributable to any process started here) | BLOCKED |
| Stage 3 refusal test: rewritten version at least as strict as the accepted original | plan | scratchpad `mutation_stage3_v2.py` (4 mutants of `access._refuse` × 2 states of a fake root, side effect measured per mutant) | the rewritten test (`tests/test_m3_core.py`) fails on every mutant with a side effect and passes on every case without one; the original fails whenever `outputs/milestone3` exists, even with no mutant (a false FAIL, which is why it was rewritten) | PASS |
| Full suite after the Phase C code | 07 | unittest discover, with `check_worktree.py snapshot`/`verify` | **349 tests, 346 pass, 0 fail, 3 skipped** (16:58–17:02 UTC); worktree verify PASS. Earlier the same day: 321 tests, 318 pass, 3 skipped | PASS |
| Baselines T1–T4, B3-tol, B2m (code and unit tests) | chunk05, chunk03, P19 | `tests/test_methods_baselines.py` | 28 tests: spec validation; B2m with w = 1 equals B2a; grey-world and histogram matching; T1/T2 bank sizes; T1/T2 source threshold re-scored; T4 formula and leakage; B3-tol refused below 29; P3 allocation; P8 dry-run rule | PASS |
| Windows store retry | engineering | `StoreRetryTests`; 15 repeats of `test_concurrent_calibrations_and_predictions` | transient `PermissionError` retried; a persistent one re-raised after 100 attempts; 15/15 repeats PASS | PASS |
| Full synthetic study (row added on 1 January 2027) | DECISIONS_PENDING, P3 | `next_study.py --qr all --seeds 0 1 2 --draws 3` | QR3 2,304 records; QR4 171 run, 9 NOT RUN; QR5 9; QR6 270 run, 30 NOT RUN; baselines 2,592 run, 48 NOT RUN. **Stopped during the allocation study**: no record of it, no exit code | INCOMPLETE; completed on 1 January 2027 |
| Synthetic demo after Phase C | 07 | `scripts/demo_synthetic.py` | exit 0, 22 s | PASS |
| Multi-server store, `processes` topology | 07 | `scripts/smoke_multiworker.py --topology processes` | 2 servers, same calibration and score | PASS |
| Multi-server store, `workers` topology (uvicorn `--workers 2`) on Windows | 07 | same, `--topology workers` | 5 of 6 PASS. 1 failed on a uvicorn start-up race on Windows (WinError 10022 in `sock.listen`), not a store defect. The first run, with the old script, hung on a pipe | INCOMPLETE on Windows; Linux CI NOT RUN |
| Decision evidence E1–E6 | DECISIONS_PENDING | `experiments/decision_evidence.py` | exit 0; numbers in [DECISIONS_PENDING.md](DECISIONS_PENDING.md) | PASS (evidence only; decides nothing) |
| Docker Compose configuration | 07 | `docker compose config` (no build, no pull) | valid; refuses to start without `LIGHTSHIFT_API_TOKEN` | PASS |
| Docker image build | 07 | — | not authorized | NOT RUN |
| New workflows on GitHub | 07 | — | YAML parses; no push authorized | NOT RUN |
| VisA pilot (Stage 6), VisA selection (P7/P8), M2AD, MVTec AD + shifts | plan, protocol | — | supervisor's written confirmation (D16) and OSF registration (D19) missing; resources BLOCKED | NOT RUN (BLOCKED) |
| Pre-registration | chunk06, D19 | — | [PREREGISTRATION_DRAFT.md](PREREGISTRATION_DRAFT.md): **draft, not registered** | NOT RUN |

## Phase 1 of 1 January 2027: backup, documentation, synthetic studies

Uncommitted tree on `85a41e4`. **Synthetic data only; no number below is a scientific result.** No code, configuration,
protocol or file under `results/` was changed. Every Python step below ran under the benchmark-access audit hook except the
launcher and the merge, which read only the synthetic records: 0 protected-path events. OS-level monitoring: NOT RUN.

| Requirement | Source | Test or command | Evidence | Status |
|---|---|---|---|---|
| Backup of all branches and of the 74 changed files | user | `git bundle verify`; restore into an empty folder | same HEAD, same `git status`, 74 files equal by SHA-256, all 239 non-ignored files equal by blob id. Same disk as the repository | PASS |
| Resource gate before the runs | user; rules D12, R6 | `resources.resource_gate` before each batch of at most 3 processes | 7 of 7 PASS: 4.31 GB needed, peak 1.15 GB per process. Not the gate of the real pilot | PASS (toy runs) |
| P3 allocation study, same settings as the interrupted run | P3, P4 | `next_study.py --qr p3`, 15 parts (5 families × 3 seeds), 3 draws | 4,590 records, exactly the cells of the design, 0 NOT RUN, 0 duplicates. The P8 dry run accepts no B2+B3 allocation at n = 50, as can happen by chance with so few images ([REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md) §1) | PASS (software) |
| QR4 at the design's minimum of 20 draws | chunk03 | `next_study.py --qr qr4 --draws 20`, seeds 0–4 | 1,900 run, 15 NOT RUN (n_calibration = 0, 1 or 5, below the minimum of 9). The 180 records of 30 December are reproduced exactly | PASS (software) |
| Full suite after the documentation changes | 07 | unittest, 21 modules in four parallel groups | 349 tests, 346 pass, 0 fail, 3 skipped (MVTec images, authors' clone, Windows symlink privilege); no file changed by the tests | PASS |
| Frozen protocols, plan and results unchanged | user | `git diff --quiet HEAD`; SHA-256 of the plan | no difference; plan `5c6416df…1dda` | PASS |
| GitHub CI on this work | 07 | — | not committed, not pushed | NOT RUN |

## Task S1 of 1 January 2027: coreset and single-family B1 ablations

Uncommitted tree on `85a41e4`. **Synthetic data only; no number below is a scientific result, and no conclusion is drawn.**
The criteria are those of [REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md) §3. The 31 study and test steps ran under the
benchmark-access audit hook; the in-memory defect checks did not, and use synthetic images only. OS-level monitoring: NOT RUN.

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| 1. Planned cells | `next_study.py --plan`; `test_study_ablations` | A2: 96 cells, 96 run, 0 NOT RUN. A4: 80 cells, 65 run, 15 NOT RUN | PASS |
| Full run, protocol seeds 0–4 | `next_study.py --qr a2-coreset`, `--qr a4-b1-family`, one seed per process | A2: 480 records run. A4: 325 run, 75 NOT RUN. Exactly the cells of the design for every seed | PASS (software) |
| 2. No shared bank | `test_study_ablations.CacheTests` | Cells that differ only by size or by families get different banks, and each record is the same alone or in a shared run. With the old cache key put back (in memory), the tests fail | PASS |
| 2. Equal budgets | Record files read back | 240 of 240 pairs equal in vectors and bytes: 7 (448 B), 76 (4,864 B) and 192 (12,288 B), which is `int(768 × percentage)`. A4 banks: 76 vectors, 4,864 B | PASS |
| 3. Never scored on a contained family | `test_study_ablations.SkippedCellTests` | 15 cells NOT RUN with the P13 reason; forcing one raises `ShiftLeakError`; the bank is checked again just before scoring | PASS |
| 4. Older records and values | Rerun compared with the older record files | Bit-identical: QR3 2,304 of 2,304; QR4 180 of 180 (30 December) and 1,915 of 1,915 (1 January); baselines 2,640 of 2,640; QR6 300 of 300. The allocation study was not rerun; its 4,590 older records still validate | PASS |
| 5. Real datasets refused | `--dataset` with each real name, for both new groups | exit code 2 | PASS |
| 6. Full suite | unittest, 22 modules in four parallel groups | 373 tests, 370 pass, 0 fail, 3 skipped (MVTec images, authors' clone, Windows symlink privilege); no file changed by the tests; 0 protected-path events | PASS |
| 7. Probe and resource gate | One-seed probe, then `resources.resource_gate` before each batch | Peak 1.15 GB per process; all 7 study batches, the extra regression batch and the suite passed the gate. Not the gate of the real pilot | PASS (toy runs) |
| 8. Frozen files | SHA-256 before and after; `git diff --quiet HEAD` | Protocols, locks, plan revision 7 and the 72 files of `results/` unchanged | PASS |
| 9. Banner | First line of each table | Present in the four summary files | PASS |
| Backup on a separate drive or machine | — | This machine has one physical disk and no external drive connected | NOT VERIFIED |
| Real-data runs of A2 and A4; GitHub CI | — | Not authorized; not pushed | NOT RUN |

## Task S2 of 1 January 2027: layer ablation (layer2, layer3, both)

Uncommitted tree on `85a41e4`. **Synthetic data only; no number below is a scientific result, and no conclusion is drawn.**
The 38 study and test steps ran under the benchmark-access audit hook; the in-memory defect checks did not, and use synthetic
images only. OS-level monitoring: NOT RUN.

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| Planned and executed cells | `next_study.py --plan`, then `--qr a1-layers`, protocol seeds 0–4 | 48 cells (3 settings × 16 conditions, vanilla PatchCore): 48 run, 0 NOT RUN. 240 records, 80 per setting, exactly the cells of the design | PASS (software) |
| Same splits and seeds | `split_sha256` in each record (IDs and pixels of every group) | One hash per seed, the same for the three settings and equal to the split the other studies build for that seed | PASS |
| Same number of bank vectors | Record files read back; `test_study_layers` | 76 in every setting (10 % of the 768 patches of the reference setting) | PASS |
| Dimensions, bytes and sizes recorded | Table below | Measured with `ndarray.nbytes`, for the toy study and for the real class | PASS |
| Configuration and tests | `configs/study_next.toml` `[ablation_layers]` (draft); `tests/test_study_layers.py` | 21 tests. Five defects put back in memory (cache key without layers, budget from each setting's own patches, layers ignored, split differing by setting, tables mixing settings) are all detected | PASS |
| Older results reproduced | Rerun compared with the older record files | Bit-identical: QR3 2,304; QR4 180 (30 December) and 1,915 (1 January); S1 480 and 400; baselines 2,640; QR6 300. The allocation study was not rerun; its 4,590 older records still validate | PASS |
| Full suite | unittest, 23 modules in four parallel groups | 394 tests, 391 pass, 0 fail, 3 skipped (MVTec images, authors' clone, Windows symlink privilege); no file changed by the tests; 0 protected-path events | PASS |
| Resource gate | `resources.resource_gate` before every batch | All PASS. Peak committed memory: 1.15 GB per study process, 1.70 GB for the WRN50 measurement. Not the gate of the real pilot | PASS (toy runs) |
| Frozen files | SHA-256 before and after; `git diff --quiet HEAD` | Protocols, locks, plan revision 7, `patchcore.py` and the 72 files of `results/` unchanged | PASS |
| Backup on a separate drive or machine | — | This machine has one physical disk and no external drive connected | NOT VERIFIED |
| Real-data run of A1; GitHub CI | — | Not authorized; not pushed | NOT RUN |

Memory, measured. The real class is WRN50 `PatchCore` with **random weights**, 12 images made in memory, 1 % coreset.

| Setting | Bank (toy study) | Bank (real class) | Candidate patches per image (real class) | Candidate bytes, 12 images (real class) |
|---|---|---|---:|---:|
| layer2 | 76 × 32 = 9,728 B | 94 × 1,024 = 385,024 B | 784 | 38,535,168 |
| layer3 | 76 × 32 = 9,728 B | 94 × 1,024 = 385,024 B | 196 | 9,633,792 |
| layer2 + layer3 | 76 × 32 = 9,728 B | 94 × 1,024 = 385,024 B | 784 | 38,535,168 |

- **The banks have equal bytes** because the reference pipeline pools every setting to 1,024 dimensions. The raw maps have 512,
  1,024 and 1,536 channels: a pipeline that kept them would not give equal memory.
- **The rest is not equal.** layer3 alone chooses its bank among four times fewer patches, so the same number of vectors is 4 %
  of its patches instead of 1 % (40 % instead of 10 % in the toy study). It also scores four times fewer patches per image.
- The toy network of this ablation is not the one of the other groups. Its numbers must not be compared with theirs.

## Task S3 of 1 January 2027: AP, F1 and AU-PRO in the study records

Uncommitted tree on `85a41e4`. **Synthetic data only; no number below is a scientific result, and no conclusion is drawn.**
Definitions: [METRICS.md](METRICS.md). The formulas already existed in `metrics.py`, which did not change; the task verified them
and added input checks, undefined values, the origin of the F1 threshold, and their place in the records. The 57 study and test
steps ran under the benchmark-access audit hook; the in-memory defect checks and the AP recheck did not, and use synthetic data
only. OS-level monitoring: NOT RUN.

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| AP against independent references | `test_secondary_metrics` | Exact fractions written from the definition and scikit-learn: equal to 12 decimals, ties included. AP recomputed from the saved raw scores of all 8,111 run records: largest difference 3.3 × 10⁻¹⁶ | PASS |
| F1 against independent references | same | Exact fractions and scikit-learn: equal to 12 decimals. In all 8,111 records, F1 equals the value computed from the recorded FPR and recall | PASS |
| AU-PRO against independent references | same | Exact fractions with a separate region search: 12 decimals. Weighted partial AUC of scikit-learn: 10 decimals. The MVTec evaluation code was not used: it is not on this machine | PASS |
| Datasets: normal only, defect only, imbalanced (5 % and 95 % defects), mixed | same | On the metrics alone and through a fitted detector with its maps | PASS |
| Undefined values and invalid inputs | same | `None` with a reason; invalid input raises an error | PASS |
| AU-PRO respects its limit | same | Changing every pixel below the first threshold over the limit changes nothing. A perfect map gives 1, a constant map gives limit / 2 | PASS |
| AP: positive class and defect rate | same | Gaussian detector of AUROC 0.92: AP 0.97 at 73 % defects and 0.54 at 5 %, equal to the analytic values within 0.01; an uninformative detector gets the defect rate | PASS |
| F1 never selects its threshold with test labels | same | Same threshold with swapped test labels and with another test set; bare numbers, unknown rules and calibration on a test image are refused | PASS |
| The tests can fail | 11 defects put back in memory | 10 detected at once. Swapping the names of the 0.30 and 0.05 limits was **not** detected at first; a test was added, and it is now | PASS after a fix |
| Existing behaviour kept | Rerun without the option | Bit-identical: QR3 2,304; QR4 1,915 (and 180 of 30 December); baselines 2,640; QR6 300; A1 240; A2 480; A4 400. With the option, every older value is also identical. The allocation study was not rerun; its 4,590 older records still validate | PASS |
| New metrics in the records | `next_study.py --secondary-metrics` | 8,111 records run, 168 NOT RUN for the reasons already known. AU-PRO undefined in the 135 perspective records, as the protocol requires | PASS (software) |
| Full suite | unittest, 24 modules | 425 tests, 422 pass, 0 fail, 3 skipped (MVTec images, authors' clone, Windows symlink privilege); no file changed by the tests; 0 protected-path events | PASS |
| Resource gate | `resources.resource_gate` before every batch | All 16 study batches PASS. The first attempt at the suite was **BLOCKED** (4.64 GB available, 5.75 GB needed for four groups) and did not start; the same tests then ran two groups at a time, each batch after a PASS | PASS (toy runs) |
| Frozen files | SHA-256 before and after; `git diff --quiet HEAD` | Protocols, locks, plan revision 7, `metrics.py`, `patchcore.py` and the 72 files of `results/` unchanged | PASS |
| Backup on a separate drive or machine | — | One physical disk, no external drive connected. The local backups give **no** protection against a disk failure | NOT VERIFIED |
| Real-data values of these metrics; GitHub CI | — | Not authorized; not pushed | NOT RUN |

The synthetic test sets of the study have 50 % defects, so their AP values cannot be compared with those of a benchmark.

## Task S4 of 1 January 2027: common record format for external comparison methods

Uncommitted tree on `85a41e4`. **Synthetic data only. This is an interface: no external method was trained, run or compared, and
C1 and C2 are still NOT RUN.** Format and limits: [COMPARATORS.md](COMPARATORS.md), written before the code.

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| Compatibility with the existing PatchCore records | Every saved record read and written again, before and after the change | 26,770 records in 22 files: all valid, all byte-identical | PASS |
| Same computation as for PatchCore | `test_study_comparators`: PatchCore passed through the external format | All metrics equal to those of the existing runner to 12 decimals, in four cases: vanilla, B3, B2a+B3, and a shift that moves pixels | PASS |
| No label reaches the external method | same | The request holds neutral IDs in a mixed order, no label and no real ID. Real IDs do reveal the label | PASS |
| No leak between groups | same | Fitting or correcting on a test or calibration image is refused; so are another split, condition, seed or draw | PASS |
| Invalid exports are refused | same | 19 cases, among them an added threshold, a missing image, a non-finite score and adaptation on the test set | PASS |
| An interface check cannot pass for a comparison | same | The schema refuses a RUN record with role C1 or C2, or with a trained method; summary tables carry a note | PASS |
| The tests can fail | 13 defects put in throwaway copies of the code | 13 detected; the unchanged copy passes | PASS |
| Full suite | unittest, 25 modules | 447 tests, 444 pass, 0 fail, 3 skipped (same reasons as for S3); no file changed by the tests; 0 protected-path events | PASS |
| Resource gate | `resources.resource_gate` | Four groups at once: **BLOCKED** (5.69 GB available, 5.75 GB needed), not started. Two groups at a time: PASS, twice | PASS |
| Frozen files | SHA-256, `git diff --quiet HEAD` | Protocols, locks, `results/` and `configs/` unchanged | PASS |
| External methods trained or compared; real data; GitHub CI | — | Not authorized; not pushed | NOT RUN |

The older studies were not rerun: `runner.py`, `metrics.py` and `conformal.py` did not change in this task.

## 1 January 2027 (evening): exploratory VisA study, real model in the API, Streamlit results tab, documentation

Real VisA photos were read for the first time here, at the user's request and **without** D16 or D19. Report:
[RAPPORT_VISA_EXPLORATOIRE.md](RAPPORT_VISA_EXPLORATOIRE.md).

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| Fast computation equals the project classes | `test_visa_exploratory` | B2a, B2b, B2c, nearest neighbours and alarm rates agree on synthetic features | PASS |
| Independent path gives the same bank | `scripts/export_bank_artifact.py --object pcb1` | 1,176 vectors and source threshold 3.346, as in the study | PASS |
| Study complete | `experiments/visa_exploratory.py`, 4 objects | 72 of 72 conditions, no error | PASS |
| Pilot objects unseen | `test_pilot_objects_are_refused` | The script refuses them | PASS |
| Real model through the API | `test_service_patchcore_model` (random weights), one manual run on `pcb1` | Calibration, prediction, refusal of reused images and damaged files | PASS |
| Web page of the API with the real model | — | Not opened in a browser | NOT RUN |
| Streamlit: both tabs | `PageTest` in its own environment, Chrome by hand | Full path, filters and launcher | PASS |
| Figures in the documents | One-off script against `results/visa_exploratoire/decalages.csv` | 72 values, 0 wrong; no broken relative link | PASS |
| Full suite | unittest, 28 modules, three parallel parts | 488 tests, 484 pass, 0 fail, 4 skipped | PASS |
| Frozen files | `git diff`, SHA-256 | Protocol files and older results unchanged; no `visa_selection.json` | PASS |
| GitHub CI, Docker image | — | Not pushed, not built | NOT RUN |

## 1 January 2027 (night): commits, first GitHub run of the new workflows, repository layout

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| Work committed by topic | Six commits, `9b2c95f` to `c743857` | 128 files; local photo folder left out | PASS |
| Nothing missing from the commits | Nine test modules in a fresh clone | 157 tests, 0 fail, 2 skipped | PASS |
| GitHub: Verify LightShift | [Run 53202511811](https://github.com/fyassine01/lightshift-patchcore/actions/runs/53202511811) on `c743857` | Every step succeeded, including the clean-checkout check | PASS |
| GitHub: Synthetic demo | [Run 53202512033](https://github.com/fyassine01/lightshift-patchcore/actions/runs/53202512033) on `c743857` | Demo, 2-worker server and Compose file check succeeded | PASS |
| Documents moved to `docs/archives/` | One-off link check over every Markdown file | 8 files moved, 0 broken relative link | PASS |
| Frozen files | `git diff` | `src/`, `configs/`, protocol, pilot plan and result tables unchanged by the move | PASS |
| `legacy-reporting.yml` on GitHub, Docker image | — | Manual workflow not started; image not built | NOT RUN |

### Correction: intermittent failure of the multi-worker smoke test

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| GitHub: Synthetic demo on `663ead7` | [Run 53205564769](https://github.com/fyassine01/lightshift-patchcore/actions/runs/53205564769) on `milestone-3-pilot` | The smoke test step failed; the same commit passed on `main` | FAIL |
| Probable cause | Old script with a fake second worker, 1 s late | It fails: 60 requests sent one by one can end before the second worker answers. The GitHub log was not read | REPRODUCED |
| Correction | `test_smoke_multiworker`, 3 tests; two real servers on Windows (`processes`) | Bursts of parallel requests for up to 90 s. A late worker passes; a missing or disagreeing worker still fails | PASS |

The suite now has 29 modules and 491 tests. Only the smoke test changed, not the API.

## 1 January 2027 (late night): bottle demonstration, architecture page, new README

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| Bottle photo groups | `test_bottle_demo`, 4 tests | Groups disjoint, test photos from the official test set only, photos refused inside the repository | PASS |
| Bottle table | `experiments/bottle_demo_measure.py`, two lightings run again | Same rows as `results/demo_bouteille/eclairages.csv` | PASS |
| Real API with the bottle bank | Three simulated lightings (`temperature-2`, `brightness-3`, `shade-3`), 30 calibration and 20 test photos | Calibration and decisions returned through HTTP | PASS |
| Full suite | unittest, 30 modules, three parallel parts | 495 tests, 491 pass, 0 fail, 4 skipped | PASS |
| Relative links | One-off check over every Markdown file | 0 broken link | PASS |
| API web page in a browser with the real model, Docker image, React interface | — | Not tested, not built, not built | NOT RUN |

### Correction: parallel first requests built several different banks

| Criterion | Test or command | Evidence | Status |
|---|---|---|---|
| GitHub: Synthetic demo on `9261e68` | [Run 53215594474](https://github.com/fyassine01/lightshift-patchcore/actions/runs/53215594474) | Two workers disagreed on the active calibration or the score | FAIL |
| Cause | Eight parallel first requests to a new server, 25 starts, one-off script | Each request built its own bank while sharing the process-wide random state: scores disagreed in 24 starts out of 25 | REPRODUCED |
| Correction | Lock around the model load and the synthetic evaluation in `service/api.py` | Same script: 0 start out of 25 disagrees | PASS |
| Regression tests | `test_service_api_v2.ParallelStartTests`, 2 tests | Fail on the old code, pass on the new code | PASS |
| Full suite after the correction | unittest, 30 modules, three parallel parts | 497 tests, 493 pass, 0 fail, 4 skipped | PASS |

Results on real images are not affected: the experiments do not use the API, and the real model reads its bank from a file.
