# Traceability matrix: project PDF to repository

State on 1 January 2027, branch `milestone-3-pilot`, HEAD `85a41e4` plus uncommitted work. **The project is not
complete.** The order of the remaining work is in [REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md).

The requirements come from the project PDF (`sujet_LightShift_PatchCore.pdf`, SHA-256 `489088a5…4185`), mainly §3, §4.3, §4.5 and §7.

## How to read it

**Status words:** DONE, PARTIALLY DONE, IN PROGRESS, NOT IMPLEMENTED, BLOCKED, NOT VERIFIED. A status describes the
**PDF requirement**, not the code: working code without a real-data result is at most PARTIALLY DONE.

**Evidence labels.** They are never interchangeable:

| Label | Meaning | May support a conclusion? |
|---|---|---|
| **REAL-v1** | Archived first delivery: real MVTec AD images, old protocol (α = 5 %, F1, one draw, simplified PatchCore) | Exploratory only. **Not** valid under the frozen protocol |
| **REAL-M2** | Milestone 2: real MVTec AD images, authors' PatchCore settings, seed 0 | Yes, for the reproduction only |
| **REAL-X** | Exploratory VisA study of 1 January 2027: real photos, simulated lighting, one seed, before D16 and D19 ([report](RAPPORT_VISA_EXPLORATOIRE.md)). It gives evidence on QR1, QR2, QR3, QR5, QR6 and A5 and changes no status below | Exploratory only |
| **CODE** | Code for the frozen protocol v2.2, with unit tests | No |
| **SYN** | Run on procedural images with a toy backbone, or random weights | No. It checks software |

**Rule sources.** *PDF* = the original subject. *Internal* = a rule the project added later (frozen protocol,
[chunk08.md](chunk08.md), milestone plans). When they differ, both are shown.

## 1. Overview

| ID | Requirement | PDF | Status | Main thing missing |
|---|---|---|---|---|
| QR1 | Origin of the degradation | §3 | BLOCKED | Real pilot (D16, D19) |
| QR2 | Ranking loss or calibration loss | §3 | BLOCKED | Real pilot (D16, D19) |
| QR3 | Which block helps what | §3 | PARTIALLY DONE | Real run |
| QR4 | Number of target images | §3 | PARTIALLY DONE | Real run |
| QR5 | Cost | §3 | PARTIALLY DONE | Timing with the real backbone; GPU figure |
| QR6 | Limits | §3 | PARTIALLY DONE | Real run; logical anomalies |
| A1 | Ablation: layers | §4.5 | PARTIALLY DONE | Real run |
| A2 | Ablation: coreset 1 / 10 / 25 % with and without B1 | §4.5 | PARTIALLY DONE | Real run |
| A3 | Ablation: n for B2 and B3 | §4.5 | PARTIALLY DONE | Real run |
| A4 | Ablation: one B1 family at a time | §4.5 | PARTIALLY DONE | Real run |
| A5 | Ablation: B2 a, b, c | §4.5 | PARTIALLY DONE | Real run |
| A6 | Ablation: B4 size and depth | §4.5 | NOT IMPLEMENTED | Required only if B4 is built; B4 is optional |
| C1 | Model of a different family | §4.3 | PARTIALLY DONE | Reverse Distillation or EfficientAD |
| C2 | Recent adaptation method | §4.3 | PARTIALLY DONE | ADShift, or another full implementation |
| B1–B3 | Scientific validation of the blocks | §4.3, §7 | BLOCKED | Every real run; GO/NO-GO 2 |
| G1 | GO/NO-GO 1, PatchCore reproduced | §7 | PARTIALLY DONE | The PDF's ± 1 is not met; written decision |
| E1 | External validation on MVTec AD 2 | §4.1, §7 | NOT IMPLEMENTED | Data, server rules, supervisor's choice |
| D1 | Docker image | §6, §7 | PARTIALLY DONE | The image was never built |
| D2 | CI | §6, §7 | PARTIALLY DONE | No GitHub run of the new workflows |
| D3 | GO/NO-GO 3, peer-team reproduction | §7 | NOT IMPLEMENTED | No team named |
| R1 | Final report, article format, at most 8 pages | §6, §7 | IN PROGRESS | All protocol v2 results |

## 2. Research questions

Real runs of QR1 and QR2 need D16 (the supervisor's written confirmation) and D19 (OSF registration). Real runs of
QR3 to QR6 also need the open decisions of [DECISIONS_PENDING.md](DECISIONS_PENDING.md) and the VisA selection (P7, P8).

| ID | Source files | Tests | Evidence available |
|---|---|---|---|
| QR1 | `src/lightshift/pilot/`, `experiments/m3_run_pilot.py`, `m3_analyze.py` | `test_m3_core`, `test_m3_analysis`, `test_m3_runner`, `test_m3_transforms_masks` | SYN: Stage 4 Run 2 ([report](MILESTONE3_STAGE4_REPORT.md)). REAL-v1: [drift.csv](../results/compact/drift.csv), [drift_correlations.csv](../results/compact/drift_correlations.csv) (bottle, correlations pooled over severities, which inflates them, [chunk03.md](chunk03.md)) |
| QR2 | same; `metrics.ranking_calibration_losses` | same; `test_metrics` | SYN: Run 2. REAL-v1: source-threshold and oracle F1 in [metrics.csv](../results/compact/metrics.csv) |
| QR3 | `study/design.py` (`qr3_cells`), `study/runner.py`, `methods/` | `test_study_next`, `test_methods_b1_b2`, `test_methods_b3_pipeline` | SYN: 2,304 records, 16 combinations × 16 conditions, 3 seeds, 3 draws (30 December). REAL-v1: partial combinations |
| QR4 | `study/design.py` (`qr4_cells`) | `test_study_next` | SYN: 1,900 records run and 15 NOT RUN, 5 seeds × 20 draws (1 January). REAL-v1: see A3 |
| QR5 | `study/runner.py` (`run_costs`) | `test_study_next` | SYN: 9 methods, toy backbone, so the times mean nothing for WRN50. REAL-v1: `results/pixel/` latencies |
| QR6 | `study/design.py` (`qr6_cells`) | `test_study_next` | SYN: 270 records run and 10 proposed cells per seed NOT RUN (noise, JPEG: not in protocol v2.2). REAL-v1: one blur and one perspective level |

| ID | Missing work | Acceptance criteria | Dependencies and blockers |
|---|---|---|---|
| QR1 | Pilot on 4 VisA objects, 5 seeds | Internal (plan D7, D9): mean Spearman ρ ≥ 0.5 at fixed severity, per layer, with intervals; a negative result counts | D16, D19, memory (D12), disk (R6), step-by-step authorization |
| QR2 | Same pilot | Internal (plan D8): SCR ≥ 0.50 for brightness and gamma; real lighting stays BLOCKED, so Milestone 3 is PARTIAL at best (D15) | Same |
| QR3 | Real run. AU-PRO, AP and F1 (PDF §4.4) are available in the study records since 1 January 2027, with `--secondary-metrics` ([METRICS.md](METRICS.md)) | All 16 combinations on every category with the same n, 5 seeds, 200 calibration draws, intervals, failures reported | VisA selection frozen; open B2 decisions |
| QR4 | Real run | B2 and B3 curves, at least 20 draws per n, 5 seeds, impossible cells reported NOT RUN with the reason | Same as QR3 |
| QR5 | WRN50 timing, one process per method; GPU figure or a written statement that no GPU was available | Median and p95 latency, bank size, build time and calibration time, hardware named | A memory gate for the WRN50 process |
| QR6 | Real run with failure analysis. The PDF also names logical anomalies, which needs MVTec LOCO AD or a written removal | All levels of blur and perspective; AU-PRO not reported for perspective (masks move) | Protocol v2.3 for extra corruptions; decision on logical anomalies |

## 3. Mandatory ablations (§4.5)

All REAL-v1 rows come from [compact_study.py](../experiments/compact_study.py): **bottle only, seed 42, 96-channel
descriptor, α = 5 %, no unit test**. They do not satisfy the frozen protocol.

| ID | Current code | Tests | Evidence available |
|---|---|---|---|
| A1 | `layer_ablation_cells`: layer2, layer3 and both, same number of bank vectors. `toy.ToyLayeredBackbone` uses the real aggregation code; `experiments/layer_bank_memory.py` measures the real class | `test_study_layers` | SYN: 48 cells run, 0 NOT RUN, 5 seeds (1 January); 76 vectors in every setting. Real WRN50 class with random weights: 94 vectors × 1,024 = 385,024 bytes in every setting. REAL-v1: [layer_pixel.csv](../results/compact/layer_pixel.csv), 16 conditions per single layer. At brightness level 2, image AUROC: layer2 0.483, layer3 0.856, both 0.902 |
| A2 | `coreset_ablation_cells`: 3 sizes × vanilla and leave-one-out B1. `coreset_with_budget` gives both the same number of vectors | `test_study_ablations`, `test_methods_b1_b2` | SYN: 96 cells run, 0 NOT RUN, 5 seeds (1 January); 7, 76 and 192 vectors, equal in all 240 pairs. REAL-v1: 56, 569 and 1,424 vectors, one condition. The B1 side is **circular**: its bank contains the tested shift |
| A3 | `qr4_cells`, `allocation_cells` (rule P3) | `test_study_next`, `test_methods_baselines` | SYN: 1,900 records run and 15 NOT RUN, 5 seeds × 20 draws (1 January); allocation study 4,590 records run, 0 NOT RUN (1 January). REAL-v1: n = 0, 1, 5, 20, 50, one draw, one condition; B3 has an infinite threshold at n = 1 and 5 |
| A4 | `b1_family_cells`: one bank per family. `augmentation_plan(bank_families=…)` still refuses the tested family | `test_study_ablations`, `test_methods_b1_b2` | SYN: 65 cells run, 15 NOT RUN under P13, 5 seeds (1 January). REAL-v1: five single-family banks, one condition; the brightness bank is **circular** |
| A5 | `methods/alignment.py` | `test_methods_b1_b2`, `test_methods_b3_pipeline` | SYN: QR3, QR4, QR6 and allocation study. REAL-v1: 18 conditions per variant, but CORAL ran only with B3, so the three are not like for like |
| A6 | `methods/adapter.py`: interface, loss, zero-initialised adapter, **untrained** | `test_methods_b3_pipeline` | none |

| ID | Missing work | Acceptance criteria | Dependencies and blockers |
|---|---|---|---|
| A1 | Real run | layer2, layer3 and both, same number of bank vectors, every condition, reported per layer | Table rule: D-ABL-layers. Real run: as QR3 |
| A2 | Real run | 3 sizes × with/without B1, equal number of vectors checked in the records, B1 never tested on a family of its bank | D-ABL-coreset. Real run: as QR3 |
| A3 | Real run only | As QR4 | As QR4 |
| A4 | Real run | 5 single-family banks × 4 unseen test families × 3 levels, plus the leave-one-out bank; the 5 seen pairs marked NOT RUN under P13 | D-ABL-B1-seen. Real run: as QR3 |
| A5 | Real run only | a, b and c compared with and without B3 at the same total n | As QR3; λ of B2c chosen on VisA |
| A6 | Nothing, unless B4 is built | If built: at least 2 sizes and 2 depths, at least 3 seeds | The team's choice; B4 needs training |

## 4. Comparators (§4.3)

T1 to T4 are **extra** baselines that the project added ([chunk05.md](chunk05.md)). T1 and T2 are PatchCore with
another bank, T3 is an image correction and T4 a threshold rule. **They satisfy neither requirement below.**

Since 1 January 2027 a common record format exists for external methods ([COMPARATORS.md](COMPARATORS.md)), tested on synthetic
data. It is an interface, not a comparison: C1 and C2 are still NOT RUN.

| ID | Source files | Tests | Evidence available | Missing work | Acceptance criteria | Blockers |
|---|---|---|---|---|---|---|
| C1 | v1: `padim()` in `compact_study.py`, a Gaussian model on 32 channels. Current code: none | none | REAL-v1: bottle, 18 conditions (AUROC 0.997 clean, 0.606 at brightness level 2). It reuses the same pretrained features, so whether it is "of a different kind" is the supervisor's call | Reverse Distillation (recommended) or EfficientAD | Clean-data AUROC close to the published value within a tolerance fixed **before** the run; same shifts, categories and seeds as PatchCore | D-COMP-family; training needs an authorization and a GPU ([chunk09.md](chunk09.md)) |
| C2 | v1: [robust_adaptation.py](../experiments/robust_adaptation.py), a simplified version of Liao et al. 2025. Current code: none | none | REAL-v1: bottle, brightness level 2, one seed: AUROC 0.937, **100 % false positives** at the source threshold | ADShift/GNL (public code) or another full method | Same protocol as the other methods; authors' settings recorded; differences from the paper listed | D-COMP-adapt; training, GPU |

## 5. Scientific validation of B1, B2 and B3

| Block | Source and tests | Evidence available | Missing work and acceptance criteria |
|---|---|---|---|
| B1 | `methods/invariant_bank.py`; `test_methods_b1_b2` | SYN. REAL-v1 robustness claim **withdrawn** (circular bank, [AUDIT.md](AUDIT.md) W1) | Less AUROC loss than vanilla at the same bank size, always on a family absent from the bank (P13) |
| B2 | `methods/alignment.py`; same tests | SYN. REAL-v1: mixed results; on `grid`, B2+B3 misses 51 of 57 defects at 60 % brightness | Internal hypothesis: at least 30 % of the lost AUROC recovered; per category, failures included |
| B3 | `conformal.py`, `methods/threshold.py`; `test_conformal`, `test_methods_b3_pipeline` | Coverage checked on simulated scores (the PDF's week 6–7 check): DONE. REAL-v1 at α = 5 % | Mean FPR ≤ α + 0.02 over 200 draws, recall reported with it, exchangeability discussed |
| Main comparison P12 | `design.allocation_cells`, `tables.p8_selection` | SYN: allocation study 4,590 records run, 0 NOT RUN (1 January), P8 rule applied as a dry run that selects nothing | B2+B3 against B3 alone, n = 20, 200 draws, paired Wilcoxon test over categories, after the VisA selection |

**GO/NO-GO 2.** PDF: "at least one block improves the target metric, otherwise switch to the diagnostic study".
Internal ([chunk08.md](chunk08.md)): the main variant, chosen in advance, improves the main metric on at least 9 of
12 VisA categories. Status: **BLOCKED**, no real run.

## 6. GO/NO-GO 1: PatchCore reproduction

Real MVTec AD images, 29 December 2026, commit `9a32bee` ([gate.json](../results/reproduction/gate.json), `test_patchcore`, `test_milestone2_prep`).

| Category | Gap to the paper | Internal rule (± 2 each, ± 1 mean) | PDF rule (± 1 each) |
|---|---:|---|---|
| screw | −1.09 | within | **outside by 0.09** |
| pill | +0.41 | within | within |
| capsule | −0.31 | within | within |
| mean | −0.33 | within | no rule on the mean |
| **Verdict** | | **PASS** | **Not met** |

- The internal rule was committed (`7442aaf`) before the gate ran and has not changed since.
- **Written supervisor approval of the internal rule: NOT VERIFIED.** The user reported it; no written record exists.
- Missing work: a dated written decision. Until then, every document must give both verdicts.

## 7. Delivery and external validation

| ID | Source files | Tests | Evidence available | Missing work | Acceptance criteria | Blockers |
|---|---|---|---|---|---|---|
| D1 | `Dockerfile` (v1), `docker/api.Dockerfile`, `docker-compose.yml` | `test_integration_delivery` (declared imports) | `docker compose config` passes | Build and run the image | `docker compose up --build` succeeds; `/health` answers; predict and calibrate work on synthetic images; image ID and size recorded | Docker engine off; authorization to download base images and torch; disk |
| D2 | `.github/workflows/` | `test_m3_ci` | 22 successful runs of "Verify LightShift", last on `fd892f0`, with the **old** `verify.yml` | Runs of the new `verify.yml`, `synthetic-demo.yml` and `legacy-reporting.yml` | All three succeed on GitHub on the same commit; run links recorded in [VERIFICATION.md](VERIFICATION.md) | Commit and push authorization |
| D3 | [REPRODUIRE.md](REPRODUIRE.md) | none | none | Another team reproduces a table | PDF: reproduced by a peer team. Internal: one table within ± 0.5 point using only the guide | No team named; needs D1, D2 and a final result |
| E1 | none for MVTec AD 2. `m2ad.py` covers M2AD, a **different** dataset | `test_milestone2_prep`, `test_reliability` (M2AD rules, metadata only) | none | Evaluation on real lighting | PDF: official results on MVTec AD 2. Its server may not allow B2a, B2c or B3, which need the lighting of each image ([chunk04.md](chunk04.md)) | D-EXT; data, licence, disk outside C:; submission quota not checked |
| R1 | [REPORT_INTERIM.md](REPORT_INTERIM.md) (draft); `Rapport_LightShift_PatchCore.pdf` (**v1**, 8 pages) | none | Protocol, reproduction gate and software checks written | Results, failure analysis, discussion | Article format, at most 8 pages, every category reported, tables with intervals, v1 and v2 never mixed | QR1–QR6, C1, C2 |

## 8. Other PDF deliverables

| Requirement | Status | Note |
|---|---|---|
| Hypotheses written and dated before the experiments (§5), plan approved by the supervisor (§7, weeks 1–2) | NOT VERIFIED | [Draft](PREREGISTRATION_DRAFT.md) only, not registered; no written approval |
| API `/predict`, `/calibrate`, `/health`, `/metrics` and web application (§6) | PARTIALLY DONE | v2 works locally with a **mock model** on synthetic images; the v1 demo uses a real bottle model |
| MLflow tracking (§6) | PARTIALLY DONE | MLflow is not installed here; v2 uses the local JSON backend. v1 runs: `results/stats/mlflow_runs.csv` |
| Tests: toy metrics, alignment, coverage (§6) | DONE | [VERIFICATION.md](VERIFICATION.md) |
| Targeted literature review (§6) | PARTIALLY DONE | Spread over `chunk01.md` to `chunk10.md`; no single review document |
| Data documentation (§6) | PARTIALLY DONE | [PROTOCOL.md](PROTOCOL.md) §3–5, `configs/datasets.toml`; no single data sheet |
| Defence and public repository (§7) | NOT IMPLEMENTED | Licence question open for `artifacts/models/` ([AUDIT.md](AUDIT.md) §5) |
