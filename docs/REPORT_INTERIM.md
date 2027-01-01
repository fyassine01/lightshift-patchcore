# LightShift-PatchCore: calibration drift versus ranking loss under lighting shifts

*Interim technical report — study design, reproduction and synthetic validation. 30 December 2026, corrected on
1 January 2027.*

> **Read this first.** This report contains **no result on the research questions QR1–QR6.** The pilot on real
> images (Milestone 3, Stage 6) and every later real-data experiment are **not authorized yet** and were **not
> run**. The only real-image results below are the PatchCore reproduction gate on MVTec AD (Milestone 2) and a
> diagnostic of the authors' code on one category, both committed earlier with their raw scores. Every other
> number comes from synthetic images or analytic formulas and checks **software**, not methods. It must not
> be read as evidence that any building block improves anomaly detection. The archived v1 delivery has exploratory results
> on real images under an older protocol; they are **not** part of this report (§6).

## Abstract

Industrial anomaly detectors such as PatchCore are fitted on normal images taken under one lighting. When the
lighting changes, two different things can go wrong: the anomaly score may stop *ranking* defective images
above normal ones (an AUROC loss), or the ranking may survive while the decision *threshold* fitted at the
source lighting becomes wrong (a calibration loss, seen as a false-positive rate far from its target). The
project asks which of the two dominates, and what a few target-lighting normal images can repair. We study
four building blocks: an invariant memory bank (B1), feature-statistics alignment (B2, variants a/b/c and an
exploratory mixed variant), a split-conformal threshold (B3) and an optional adapter (B4). We compare them
with four simple baselines (T1–T4), and every method gets the same target-image budget. This interim report
covers three things. The first is the frozen protocol and its single main comparison. The second is the
reproduction of PatchCore against the published numbers, a gate that passed under the frozen rule. The third
is the software that implements the study, validated end to end on synthetic data with leakage guards and
access audits. It also states precisely what remains blocked and why.

## 1. Research questions

| | Question | Status |
|---|---|---|
| QR1 | Where does the degradation come from (channel-statistics drift vs AUROC / AU-PRO drop)? | pilot code ready; real pilot NOT RUN |
| QR2 | Ranking loss vs calibration loss: share of the balanced-accuracy loss caused by the threshold | pilot code ready; real pilot NOT RUN |
| QR3 | Which block helps what (full B1 × B2 × B3 design, 16 combinations)? | design + synthetic runner; real NOT RUN |
| QR4 | How many target images (separate B2 and B3 curves)? | design + synthetic runner; real NOT RUN |
| QR5 | What cost (p95 latency, bank size, build time)? | synthetic runner; real NOT RUN |
| QR6 | Which limits (perspective, blur)? | design + synthetic runner; real NOT RUN |

The proposed hypotheses and their numeric criteria are in [PREREGISTRATION_DRAFT.md](PREREGISTRATION_DRAFT.md),
Part B. They are **not validated** and **not deposited**.

## 2. Methods

**Detector.** PatchCore with the authors' configuration: torchvision Wide-ResNet-50-2 (ImageNet V1), layer2
(512 × 28 × 28) and layer3 (1024 × 14 × 14) features, 3 × 3 local aggregation, a 1024-dimensional
embedding, the authors' approximate greedy coreset at 1 %, k = 1, and the image score is the largest
squared-L2 patch distance. Resize 256 and centre crop 224.

**B1 — invariant bank.** The source normals are augmented with protocol lighting shifts, and the coreset is
rebuilt **at the vanilla bank size** (`coreset_with_budget`), so B1 costs no extra memory or latency. The
family under test is always left out of the bank (P13).

**B2 — alignment** of the target features to the source statistics, all estimated on the 1024-d embedding
(open decision D-B2-space):
- **B2a:** per-channel mean and standard deviation from the correction images.
- **B2b:** per-image instance normalisation; it needs no target images.
- **B2c:** CORAL with an explicit shrinkage λ (open decision D-B2c-λ).
- **B2m (exploratory):** B2a computed with the pooled source and target moments at an explicit target weight w;
  w = 1 is B2a exactly.

**B3 — split-conformal threshold.** The threshold is the k-th smallest of n_cal target normal scores, with
k = ⌈(n_cal + 1)(1 − α)⌉ and α = 0.10. At least 9 images are required (P2); fewer are refused, never turned into
an infinite threshold. Under exchangeability the realised FPR follows Beta(n_cal + 1 − k, k).

**B3-tol** is a 95 % tolerance limit (δ = 0.05), reported as a separate method (P19). It needs n_cal ≥ 29.

**B4** is an interface, a zero-initialised residual adapter and a loss. It is **not trained**, and no claim is
made about it.

**Baselines** ([chunk05.md](chunk05.md)):
- **T1:** a bank built from the target normals only.
- **T2:** the source bank plus target patches, "the baseline to beat" ([chunk10.md](chunk10.md)).
- **T3:** grey-world (T3gw) or histogram matching to the pooled source histogram (T3hm), applied to every image
  before the network.
- **T4:** mean + 3 sample standard deviations of the target calibration scores. It is not conformal and has no
  guarantee.

T1 and T2 recompute the source threshold with their new bank. The bank-size rule of T1, the mode of T2 and the
B2m weight have **no default**; they are open decisions ([DECISIONS_PENDING.md](DECISIONS_PENDING.md)).

## 3. Protocol (frozen v2.2, [PROTOCOL.md](PROTOCOL.md))

- **Budget (P3):** n ∈ {10, 20, 30, 50} target normal images; **every method gets the same n**, the simple
  baselines included. `design.allocation` enforces this rule:
  - correction + threshold methods split n into (n_correction, n_calibration);
  - threshold-only methods use (0, n);
  - correction-only methods use (n, 0).
- **Allocation (P4):** the grid of n_calibration per n. The correction and calibration images are disjoint in
  every draw (P5).
- **Draws (P6):** 200 calibration draws and at least 20 correction draws per cell.
- **Selection (P7, P8):** the allocation and the B2 variant are chosen on VisA + synthetic shifts only. The rule
  is the highest mean recall among allocations whose mean FPR is ≤ α + 0.02 (P18), with ties going to the
  larger n_cal. The choice is written once into `configs/visa_selection.json` (P21), and evaluation refuses to
  start without it.
- **Main comparison (P12):** B2 + B3 at the frozen allocation versus B3 only (all n to calibration), at n = 20:
  - primary endpoint: recall at the calibrated threshold, averaged over 200 draws, per category;
  - test: two-sided Wilcoxon signed-rank paired by category;
  - datasets: M2AD (single-view cross-illumination, 10 categories) and MVTec AD + synthetic shifts
    (15 categories).
- **Statistics (P11):** specimen-level cluster bootstrap, and Holm correction for the exploratory comparisons.
- **Reporting (P15):** every category is reported, failures included.

**Milestone 3 pilot plan** (revision 7, SHA-256 `5c6416df…1dda`):
- data: the VisA development objects cashew, chewinggum, fryum and pipe_fryum;
- QR1 criterion: mean ρ ≥ 0.5;
- QR2 criterion: SCR ≥ 0.50 for brightness and gamma.

Both criteria are exploratory operational rules (D9), not statistical tests.

## 4. Results

### 4.1 PatchCore reproduction gate (real images, MVTec AD; Milestone 2)

Run at commit `9a32bee`, clean tree, seed 0, CPU, on 29 December 2026 ([MILESTONE2_FINAL_REPORT.md](MILESTONE2_FINAL_REPORT.md)).

| Category | Image AUROC (ours) | Published | Gap |
|---|---:|---:|---:|
| screw | 95.31 | 96.4 | −1.09 |
| pill | 97.41 | 97.0 | +0.41 |
| capsule | 97.69 | 98.0 | −0.31 |
| mean | | | −0.33 |

The frozen gate rule was each category within ± 2 and the mean within ± 1. Under that rule the gate is a
**PASS**, and the delegated review accepted it. The project brief's own rule is stricter, ± 1 per category, and it is
**not met**: screw is outside by 0.09. No written approval of the ± 2 rule by the supervisor exists (NOT VERIFIED), so
both verdicts are reported. AUROCs recomputed from the raw scores match to 4 decimals.

### 4.2 Authors' code on screw (diagnostic, separate from the gate)

The authors' command line gives **97.40** on the same 160 images. Per-image scores differ from ours
(Spearman 0.930), so the two implementations are **not** equivalent on real data. An earlier synthetic check
had matched them to 5 × 10⁻⁷. The authors' code leaves the backbone in training mode, and one forward pass in
`load()` changes 43 of 53 BatchNorm layers. Whether this explains the gap is **not tested**
([MILESTONE2_DIAGNOSTIC_SCREW.md](archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md)).

### 4.3 Software validation (synthetic only)

| Check | Outcome |
|---|---|
| Full test suite, 30 December 2026 | 349 tests: 346 pass, 0 fail, 3 skipped (missing MVTec fixture, reference clone, Windows file symlinks) |
| Benchmark-access audit (an audit hook on every open/list/stat of the dataset roots) during the suite, the demo, the evidence script and the synthetic studies | 0 protected-path events in every audited step. Stage 4 Runs 1 and 2, the AU-PRO check and the bootstrap timing ran before the hook and are not covered |
| Synthetic studies | QR3 (2,304 records), QR5, QR6 and baselines: run on 30 December. Allocation study (4,590 records) and QR4 at 20 draws (1,900 run, 15 infeasible): run on 1 January 2027, after the 30 December run was interrupted |
| Worktree non-mutation check around the suite | PASS |
| AU-PRO bootstrap acceleration vs exact AU-PRO | 8 cases, largest error 2.97 × 10⁻⁴ |
| Leakage guards | reuse of bank, source-calibration, correction or calibration images is refused (tests for B2, B3, T1, T2, T4) |
| Conformal mechanics | analytic Beta FPR table reproduced; simulated coverage within tolerance (tests) |

Two analytic observations matter for the real study (evidence E5, [DECISIONS_PENDING.md](DECISIONS_PENDING.md)):

- The FPR spread of B3 depends only on n_cal: at n_cal = 20 the 5th–95th percentile range is 1.8–21.6 %; at
  n_cal = 9 it is 0.6–28.3 %.
- The mean FPR is a **sawtooth** in n_cal. It equals 1/(n_cal + 1) for n_cal = 9–18, where k = n_cal, and is back
  at 0.10 at n_cal = 19.

The P8 selection rule therefore tends, all else equal, to favour the n_cal values where k < n_cal. This is a
property of the conformal rank, and a P8 result must be read with it in mind.

### 4.4 Resource measurements (Milestone 3, Stage 4; WRN50 with random weights, synthetic images)

The chewinggum-sized workload ran to completion:
- 11,561 forward passes at 0.635 s each, 2 h 03 min in total;
- peak committed memory 4.52 GB, 7.7 % above the plan's estimate.

The capsules workload never started: its memory precondition was not met. A real run's memory rule (D12) and
disk rule (R6) are **BLOCKED** on this machine:
- D12 needs 5.65 GB of available commit, but 4.36 GB was available;
- R6 needs 7.08 GB of free disk, but 3.47 GB was free after the run and 1.54 GB at the time of this report.

Details are in [MILESTONE3_STAGE4_REPORT.md](archives/jalons/MILESTONE3_STAGE4_REPORT.md).

## 5. Engineering

The API v2 (FastAPI) serves `/predict`, `/calibrate`, `/health` and `/metrics`, plus versioned calibrations
with rollback. It guards against misuse in several ways:
- every response states that the default model is a mock on synthetic textures;
- α is fixed at 0.10;
- the demonstration split and the B2c λ are labelled as demonstration values, and a non-mock model refuses
  them;
- calibrations are immutable files shared by several workers. On Windows, transient `PermissionError`s are
  retried, and a persistent one is re-raised.

The rest of the stack:
- a static French web interface;
- Docker Compose that refuses to start without an API token (the image is **not built** yet);
- GitHub Actions workflows: verification, a synthetic demo, and legacy reporting isolated in a manual workflow;
- tracking through MLflow when it is installed, and local JSON runs otherwise.

Full details: [ENGINEERING_GUIDE.md](ENGINEERING_GUIDE.md).

## 6. Threats to validity and limits

- **No real lighting.** Without the M2AD images or another real-lighting set, the real-lighting checkpoint
  ("≥ 3 AUROC points or FPR doubled", chunk08) cannot be evaluated, and Milestone 3 is PARTIAL at best (D15).
- **Implementation gap on real data** (§4.2): our PatchCore and the authors' command line disagree per image. A
  conclusion about PatchCore must state which implementation it uses.
- **Synthetic shifts** are global photometric transforms. They do not model shadows, specular highlights or
  sensor noise.
- **The B1 result of the archived v1 delivery is withdrawn** ([AVANCEMENT.md](archives/v1/AVANCEMENT.md)): its bank contained
  the shift under test.
- **Incomplete coverage of the project brief.** The layer, coreset-size and single-family B1 ablations are not in the
  current study design. Reverse Distillation (or EfficientAD) and a full recent adaptation method are not implemented. v1
  holds only limited versions, on one category and outside the protocol
  ([TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md)).
- **External validation.** The brief names MVTec AD 2; the frozen protocol makes M2AD the main real-lighting set. This
  difference needs the supervisor's decision.
- **Open decisions** (§2) must be frozen before any confirmatory run. Synthetic data cannot select them.

## 7. What remains, and what it needs

| Step | Needs |
|---|---|
| Stage 5: the supervisor's dated written confirmation (D16) and an OSF registration (D19) | the supervisor; the user |
| Commit of the Milestone 3–4 code (the registration must quote it) | the user's authorization |
| Stage 6 pilot on VisA (preflight 6a–6d, then 6e) | Stage 5; commit available ≥ 5.65 GB (D12; 4.36 GB measured) and ≥ 7.08 GB free on the output volume (R6; C: had 1.54 GB on 30 December and about 15 GB on 1 January 2027, a reading and not a passed gate), or another output volume; step-by-step authorization |
| VisA selection (P7, P8) → `configs/visa_selection.json` | real-data authorization |
| M2AD, MVTec AD + shifts, 200 draws | data on a non-C: volume; authorization |
| Ablations 1, 2 and 4, and the two comparators | code ([REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md)); training authorization and a GPU for the comparators |
| Docker image build, Linux CI run of the new workflows | authorization (network, image pull) |

## AI-use statement

The code, the tests and this report were written with an AI assistant (Claude Code), and every number was
produced by a command whose output is kept. The scientific rulings recorded in the plan come from a delegated
reviewer (ChatGPT, under a delegation reported by the user). None of them is confirmed by the supervisor in
writing.
