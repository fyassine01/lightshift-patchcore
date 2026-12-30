# Milestone 3: QR1/QR2 synthetic pilot, plan (DRAFT)

> **Status: DRAFT, revision 7. Decisions recorded; nothing frozen.** Written on 30 December 2026 on branch `milestone-3-pilot` at `f9f178d`.
> Nothing in this file is frozen or preregistered, and no decision is confirmed by the supervisor in writing. No Milestone 3 experiment, smoke test or dataset read has been run. Every number below is either taken from a cited repository file or marked as an estimate.
>
> **Revision 2 (30 December 2026):** §18 gives a justified recommendation for every open decision (D1–D17, plus three new ones, D18–D20). §19 lists protocol conflicts and amendments, §20 gives the GO/NO-GO. The recommendations were written by Claude (Claude Code). As reported by the user, they are to be reviewed by ChatGPT, acting under a delegation from the supervisor (§0). They are **proposals**: none is approved. Where an earlier section says "OPEN (Dx)", the recommendation is in §18.
>
> **Revision 3 (30 December 2026):** records four decisions by the delegated reviewer (ChatGPT), relayed by the user: D13, D16, D17 and D19 (§16, §18). §14, §17, §19 and §20 are reconciled with them. Two new open questions, D21 and D22, follow from their wording. All other decisions remain OPEN / NEEDS APPROVAL.
>
> **Revision 4 (30 December 2026):** records the delegated reviewer's (ChatGPT's) rulings on every remaining decision, relayed by the user: D1–D12, D14, D15, D18 and D20–D22 (§16, §18). The reviewer **amended** D8 and D18 and approved the others, some with conditions. The stages are reordered (§17): 3 = implementation and fake-data tests; 4 = synthetic-only software and resource checks; 5 = the supervisor's written confirmation and the OSF registration; 6 = first real-data access (mask and visual preflight, then the authorized pilot). §3–§15, §19, §20 and Appendix A are reconciled with the rulings. The rulings leave a few points to the implementation. §18.1 lists them for the final review, as OPEN / NEEDS APPROVAL. Every decision D1–D22 is now taken, and **none is confirmed by the supervisor in writing**. The OSF registration is **NOT DONE**, and so are the visual check and the crop check.
>
> **Revision 5 (30 December 2026):** records the delegated reviewer's (ChatGPT's) rulings on the implementation points R1–R8 of revision 4, relayed by the user (§18.1):
> - approved: R2 and R6;
> - approved with refinement: R1 and R4;
> - approved with condition(s): R5, R7 and R8;
> - amended: R3.
>
> Reconciled with them:
> - the methods (§3.5, §4.1, §5, §7.3, §10, §11), with a new VisA licence record (§7.4);
> - the register (§16), the stages (§17), the decision entries (§18), the conflicts (§19), the GO/NO-GO (§20) and Appendix A.
>
> Two readings of the rulings remain for the final review (§18.2). R1–R8 are the delegated reviewer's decisions, **not** confirmed by the supervisor in writing. The OSF registration, the mask-encoding inspection, the crop check and the visual check are **NOT DONE**.
>
> **Revision 6 (30 December 2026):** records the delegated reviewer's rulings on the two readings of revision 5, relayed by the user. V1 (crop-loss denominator) is **APPROVED**, and V2 (drift statistics in Git) is **APPROVED WITH REFINEMENT** (§18.2). The register (§16), the methods (§3.4, D20), the storage rules (D17, D22), the stages (§17), the conflicts (C7), the GO/NO-GO (§20) and Appendix A are updated to match. No item remains OPEN / NEEDS APPROVAL. V1 and V2 are the delegated reviewer's decisions, **not** confirmed by the supervisor in writing.
>
> **Revision 7 (30 December 2026):** consistency correction of the gates in §17 and §20, as requested by the user:
> - Stage 3: GO after the plan-only commit.
> - Stage 4: GO after Stage 3, subject to its own synthetic checks, with no supervisor confirmation and no OSF registration required.
> - Stage 5: PENDING.
> - Stage 6: NO-GO until Stage 5 is complete and the real-data preflight and resource gates pass.
> - Real lighting: BLOCKED.
>
> No scientific decision is changed.

Statuses used for results and stages: **PASS**, **FAIL**, **BLOCKED**, **NOT RUN**, **NOT DONE**, **PARTIAL**, **OPEN / NEEDS APPROVAL**.

Statuses used for stage gates (§17, §20):
- **GO**: the stage may start once the event named with it has happened.
- **PENDING**: the stage waits for actions outside this repository.
- **NO-GO**: the stage may not start.
- **BLOCKED**: the stage cannot be done under the current protocol or data.

Statuses used for decisions, by provenance:
- **APPROVED — delegated reviewer:** decided by ChatGPT under the delegation S6 as reported by the user, and relayed by the user. **Not** confirmed by the supervisor in writing.
- **APPROVED WITH CONDITION(S) — delegated reviewer:** the same, with one or more conditions. Each is listed and is either met or not met.
- **AMENDED — delegated reviewer:** the reviewer changed the recommendation. The amended text, as relayed by the user, is the decision. Not confirmed by the supervisor in writing.
- **APPROVED WITH REFINEMENT — delegated reviewer:** the reviewer approved the proposal and made it more precise. The refined text, as relayed by the user, is the decision. Not confirmed by the supervisor in writing.
- **CONFIRMED — supervisor (written):** a dated written record from the supervisor exists and is cited. **No decision has this status today.**
- **OPEN / NEEDS APPROVAL:** not decided. After revision 6 no item has this status.

## 0. Decisions reported by the user

The user reported on 30 December 2026 that the supervisor confirmed the decisions below. **No written record of them exists in the repository.** Their exact date and source (email, meeting) still have to be verified and recorded (decision D16). Until then, the repository still says "± 1 question open" ([VERIFICATION.md:171](VERIFICATION.md)) and "Milestone 3 will not start before you have reviewed that point" ([MILESTONE2_HANDOVER.md:9](MILESTONE2_HANDOVER.md), [MILESTONE2_FINAL_REPORT.md:8](MILESTONE2_FINAL_REPORT.md)).

| # | Decision as reported | Recorded in the repository |
|---|---|---|
| S1 | Default BatchNorm behaviour: keep the pretrained statistics | no |
| S2 | Milestone 2 tolerance stays frozen: ± 2 points per category, ± 1 on the mean | no (frozen rule itself is in `configs/reproduction.toml`) |
| S3 | Milestone 3 = QR1/QR2 pilot | consistent with [AUDIT.md:66](AUDIT.md) |
| S4 | B1, B2, B3, T1–T4 belong to the next milestone | consistent with [AUDIT.md:67](AUDIT.md) |
| S5 | C1/C2 BatchNorm diagnostic: BLOCKED — resource constraints | no |
| S6 | Scientific decision-making for Milestone 3 is delegated to ChatGPT, acting as the user's research instructor. The open decisions are therefore reviewed by ChatGPT, not answered one by one by the supervisor | no (reported by the user, 30 December 2026; no written record of the delegation in the repository) |

The project requires an AI-use log ([AUDIT.md:71](AUDIT.md), "RESULTS.md (French, with AI-use log)"). This plan therefore records who proposed each decision (Claude) and who took it (ChatGPT, per S6).

Revision 3: S1–S6 remain "reported by the user, not documented". Under D16 (§18), a dated written confirmation from the supervisor of S1–S5 and of the delegation S6 is required before any real-data experiment. Even when it exists, it confirms the delegation, not each delegated decision. A decision is marked "CONFIRMED — supervisor (written)" only if the written record names it.

Revision 4: unchanged. Every decision D1–D22 has now been taken by the delegated reviewer, and none is "CONFIRMED — supervisor (written)". Under D21 the written confirmation must exist before the first access to any benchmark image or mask (Stage 6). It is obtained in Stage 5.

Revision 5: unchanged. The rulings on R1–R8 are also the delegated reviewer's, not the supervisor's. Revision 6: the same holds for V1 and V2.

## 1. Objective and scope

- **QR1:** does the drift of per-channel feature statistics go together with the loss of detection performance, at a fixed severity?
- **QR2:** under a shift, how much of the balanced-accuracy loss comes from the threshold (calibration) and how much from the ranking?
- **In scope:** vanilla PatchCore (the Milestone 2 implementation, pretrained BatchNorm statistics), synthetic shifts only, frozen protocol v2.2.
- **Out of scope:** B1, B2, B3, T1–T4, competing methods, M2AD, MVTec AD 2, any real-lighting experiment, B4.
- **Not claimed:** synthetic shifts do not validate robustness to real lighting (§12).

## 2. Authoritative references

Precedence: chunk10 wins, then the latest chunk ([PROTOCOL.md:28](PROTOCOL.md)).

| Topic | Source |
|---|---|
| Frozen protocol | [PROTOCOL.md](PROTOCOL.md) v2.2, [configs/protocol_v2.2.toml](../configs/protocol_v2.2.toml), hash `a39069a0…1a5c`, tag `protocol-v2.2-frozen` |
| QR1, QR2 definitions and proposed criteria | [chunk03.md:25-41](chunk03.md) (critique), [chunk03.md:110-111](chunk03.md) (proposed hypotheses) |
| Pilot timing and checkpoint | [chunk08.md:71](chunk08.md), [chunk08.md:108](chunk08.md) |
| Preregistration | [chunk06.md:72-76](chunk06.md), [AUDIT.md:72](AUDIT.md), [VERIFICATION.md:74](VERIFICATION.md) |
| Novelty of QR2 | [chunk10.md:16](chunk10.md), [chunk10.md:107](chunk10.md) |
| Metrics | `lightshift.metrics`: `channel_drift` (l. 170-177), `ranking_calibration_losses` (l. 90-107), `oracle_threshold` (l. 82-87), bootstraps (l. 180-308) |
| Shifts | `lightshift.shifts` (l. 18-34, 63-100) |
| Groups | `lightshift.splits` (l. 22-23, 30-83) |
| Threshold | `lightshift.conformal.conformal_threshold` |

**Key finding.** The frozen protocol contains **no rule for QR1 or QR2**. `PROTOCOL.md` and `protocol_v2.2.toml` define the B2/B3 allocation study and the main comparison only. They do not mention the pilot, Spearman, drift or ranking/calibration losses. The pilot design therefore rests on chunk03, chunk08 and AUDIT.md, and every pilot-specific choice below needs approval.

## 3. QR1 methodology

### 3.1 What is specified

- Drift = mean over channels of |μt − μs| / σs, **per layer** ([chunk03.md:30](chunk03.md); [AUDIT.md:66](AUDIT.md)). Implemented as `metrics.channel_drift`. It drops channels with σs ≤ 1e-6 and raises an error if every channel has zero variance. It is unit-tested (`tests/test_metrics.py:151-155`) but **not called by any experiment script**.
- Source statistics on **all** source patches, before the coreset ([AUDIT.md:25](AUDIT.md), D3).
- ρ of Spearman **within each severity level and each category**, then averaged ([chunk03.md:31](chunk03.md)), per layer, with a bootstrap interval ([chunk03.md:110](chunk03.md)).
- Criterion: mean ρ ≥ 0.5 per layer ([chunk03.md:110](chunk03.md)). **D9, APPROVED WITH CONDITIONS:** it is an **exploratory operational criterion, not statistical proof**.

### 3.2 Number of points per correlation (verified)

Within one (category, severity) cell, only the shift family varies. `[shifts].test_families` has 5 families, and `colour_only = ["temperature"]` ([protocol_v2.2.toml:78-82](../configs/protocol_v2.2.toml)). So each ρ has **5 points** on colour categories and **4 points** on greyscale ones (grid, screw, zipper; [PROTOCOL.md:129](PROTOCOL.md)). The limit families (blur, perspective) are not among the 5.

Exact null distribution of ρ, with no ties (computed by enumerating all permutations, 30 December 2026):

| Points | Distinct ρ values | P(ρ = 1) | P(ρ ≥ 0.8) | P(ρ ≥ 0.6) |
|---|---|---|---|---|
| 4 | 11 | 1/24 = 4.2 % | 4/24 = 16.7 % | 5/24 = 20.8 % |
| 5 | 21 | 1/120 = 0.8 % | 8/120 = 6.7 % | 21/120 = 17.5 % |

Consequences, to state in the report before any result:
- One cell's ρ is close to uninformative. With 4 points even ρ = 1 happens by chance in 1 case out of 24.
- The cells are not independent: the same 5 families reappear at each severity, so how harsh each family is shows up again in every cell. Averaging over severities does not divide the noise by √3.
- Fixing the severity removes the shared "severity" confound ([chunk03.md:27](chunk03.md)), not the "family harshness" confound. Level k of one family is not calibrated against level k of another.
- A bootstrap interval reflects sampling noise of images only. The 5 families are fixed design points, not a sample of possible lighting changes.
- Correlation is not causation. The causal test is B2, in the next milestone ([chunk03.md:29](chunk03.md)).

### 3.3 Feature definition (Gap 4), D6 APPROVED

- PatchCore's embedding (`embed_feature_maps`, [patchcore.py:205-220](../src/lightshift/patchcore.py)) mixes layer2 and layer3 channels through `adaptive_avg_pool1d` to 1024 dimensions. Its channels are not per-layer channels. **Per-layer drift must use the raw outputs of `FeatureExtractor`** ([patchcore.py:157-180](../src/lightshift/patchcore.py)).
- Raw layer shapes for a 224 × 224 input with torchvision `wide_resnet50_2`: layer2 = 512 channels × 28 × 28, layer3 = 1024 channels × 14 × 14. These are architecture facts. **To be confirmed by a shape assertion in Stage 3** (code not run in Stage 2).
- Statistic unit (**D6, APPROVED**): each spatial position of the raw map (784 per image for layer2, 196 for layer3), not the `Unfold` 3 × 3 patches, whose zero padding would bias the means. Positions are **descriptive observations only**. They give μ and σ, and never an inferential sample size: inference resamples images (D4, §10).
- Layer outputs follow a ReLU, so values are ≥ 0, and some channels may have σs ≈ 0. Report how many channels `channel_drift` drops per layer and seed.
- Accumulate sums and sums of squares in float64 to avoid cancellation.
- `embed()` does not expose the raw maps today. Stage 3 must add an opt-in way to read them **without changing the default path**, verified by the existing gate tests and an unchanged gate config hash.

### 3.4 Source and target statistics (Gap 4), D5 APPROVED

- μs, σs: the raw maps of the **bank** group, unshifted, per split seed (all positions, before the coreset).
- μt: the raw maps of the **target pool** group (80 training normals, §7; same rule for MVTec AD and VisA) under each shifted condition, per split seed. **D5, APPROVED:** no label and no test image is used.
  - The pool is separate from the test by construction: it comes from `train/good`, the test from `test/*`, and `split_scenes` keeps it disjoint from the bank and the source calibration.
  - It needs no label, and it measures the lighting drift of normal images, not the content of defects.
  - Rejected alternatives: shifted test images (would mix in defects and use the test); shifted test normals only (needs test labels to choose them).
- Also report drift at the **reference** condition (unshifted pool vs bank): the sampling noise floor of the index.
- Storage (**V2, APPROVED WITH REFINEMENT**): the compact sufficient statistics of every reported drift are kept in Git, so that the drift can be reconstructed independently (§18.2).

### 3.5 Performance outcome (Gap 5)

| Metric | Role in QR1 | Source | Validity per family |
|---|---|---|---|
| Image AUROC drop = AUROC(reference) − AUROC(shifted), same seed, same test images | **primary** (D7) | [chunk03.md:110](chunk03.md); P10 | all families |
| AU-PRO drop at FPR 0.30 and 0.05 | named in the QR1 hypothesis, complementary in P10. **D7, APPROVED:** AU-PRO at 0.30 is the **secondary** outcome, with its own conclusion; 0.05 is supplementary | [chunk03.md:110](chunk03.md); [PROTOCOL.md:47](PROTOCOL.md) | valid for the 5 test families and blur (no pixel moves); **NOT RUN for perspective**, which moves pixels and invalidates the masks ([PROTOCOL.md:129](PROTOCOL.md), `shifts.MOVES_PIXELS`) |
| Pixel AUROC | secondary (P10), supplementary | | same as AU-PRO |
| "Correcting the drift (B2) reduces the drop" | **not part of Milestone 3** (B2 is next milestone) | [chunk03.md:110](chunk03.md) | — |

The existing test `test_photometric_shifts_do_not_move_pixels` covers brightness, gamma and temperature only ([VERIFICATION.md:33](VERIFICATION.md)). Stage 3 should extend it to contrast, shade and blur.

AU-PRO and pixel AUROC use the masks of the pilot mask pipeline (§5): encoding-aware binarization (R3) and nearest-neighbour resizing (R4). They do not use the Milestone 2 bilinear mask transform.

### 3.6 Aggregation over seeds, D3 APPROVED

Per (category, seed, condition): drift (layer2, layer3) and AUROC drop. Then the mean over the 5 seeds per (category, condition). Then ρ over families within (category, severity). Then the mean over categories and severities, per layer. Also report the ρ of each seed, to show the spread. **D3, APPROVED:** average over the seeds first, then compute Spearman's ρ. The per-seed ρ is reported only as a spread.

## 4. QR2 methodology

Implementation `metrics.ranking_calibration_losses(ref_labels, ref_scores, shift_labels, shift_scores, source_threshold)` ([metrics.py:90-107](../src/lightshift/metrics.py)), from [chunk03.md:37-40](chunk03.md):

| Quantity | Definition |
|---|---|
| `ba_reference_oracle` | BA on the unshifted test set at its oracle threshold |
| `ba_shifted_oracle` | BA on the shifted test set at its oracle threshold |
| `ba_shifted_source` | BA on the shifted test set at the fixed source threshold |
| **ranking loss** | `ba_reference_oracle − ba_shifted_oracle` |
| **calibration loss** | `ba_shifted_oracle − ba_shifted_source` |
| **BA loss (total)** | `ba_reference_oracle − ba_shifted_source` = ranking loss + calibration loss, **exactly** |

BA = (recall + 1 − FPR) / 2, decision `score > threshold` ([metrics.py:55-79](../src/lightshift/metrics.py)).

Properties, derived from the code:
- **Calibration loss ≥ 0 always.** The oracle searches every distinct score plus one value below the minimum, and BA only changes at those points.
- **Ranking loss can be negative**, when the shifted set happens to be easier to separate. So the total can be ≈ 0 or negative.
- **The oracle threshold uses test labels.** It is a diagnostic only, never a method ([metrics.py:82-83](../src/lightshift/metrics.py)). It is optimistic, more so on small test sets; the bias is similar on both sides of the ranking loss.
- **Reference calibration loss.** The source threshold is set from 20 normals, so even without a shift its FPR spreads widely: at n = 20, α = 10 %, the 95th percentile is 21.6 % ([chunk03.md:67](chunk03.md)). The pilot reports, for each seed, the reference FPR, recall and BA at the source threshold, and the reference calibration loss `ba_reference_oracle − ba_reference_source`, as a baseline.

Mandatory outputs per (category, seed, condition): ranking loss, calibration loss, BA loss, FPR and recall at the source threshold (with the exact Clopper-Pearson interval and the LOW SAMPLE flag, §4.1 of the protocol), and image AUROC per lighting ([chunk03.md:111](chunk03.md)). Oracle-threshold values are labelled "diagnostic only". **F1 is not used** ([chunk03.md:33-35](chunk03.md); P10 lists it as secondary only).

### 4.1 Signed contribution ratio (Gap 6), D8 AMENDED

- Source of the criterion (a chunk03 proposal): "at least 50 % of the BA loss comes from the threshold, for brightness and gamma" ([chunk03.md:111](chunk03.md)). The severities it applies to are not stated there; D8 pools the 3 levels.
- A plain ratio calibration loss / BA loss is **unstable or undefined** when the BA loss is near 0 or negative, and it exceeds 1 when the ranking loss is negative.
- On MVTec AD one false alarm moves BA by 1 / (2 × test normals): 1.2 points for screw (41 normals), 1.9 for pill (26), 2.2 for capsule (23), counted from `results/reproduction/*/scores.csv`. On VisA: 1.0 point (50 normals), 0.83 for capsules (60).
- **D8, AMENDED — delegated reviewer.**
  - The quantity is called the **signed contribution ratio** (SCR), not a percentage share. It is written as a ratio (for example 0.62), not as a percentage.
  - SCR_f = Σ calibration loss / Σ BA loss, over the cells of family f: all 3 levels × all objects, each cell being the mean over the 5 seeds.
  - It is computed **only when the mean BA loss over those cells is ≥ 0.05**. Otherwise it is reported as "SCR undefined (mean BA loss < 0.05)". A per-cell SCR is reported only for cells whose BA loss is ≥ 0.05.
  - The numerator (Σ calibration loss) and the denominator (Σ BA loss) are **reported separately** next to every SCR, with Σ ranking loss.
  - **No clipping.**
  - Range. Calibration loss is never negative (§4), and the 0.05 condition makes the denominator positive, so SCR cannot be negative. SCR > 1 happens exactly when Σ ranking loss < 0. The shifted test sets are then, in sum, easier to rank than the reference, and the threshold costs more than the whole BA loss. The ranking contribution, 1 − SCR, is negative in that case. Every value above 1, and every negative ranking contribution, is reported as it is and explained in the text.
  - Bootstrap (**R7, APPROVED WITH CONDITION**):
    - The eligibility rule (mean BA loss ≥ 0.05) is applied to **every bootstrap replicate**.
    - The counts of valid and invalid replicates are reported.
    - The interval is computed from valid replicates only. It is labelled "conditional" if any replicate was excluded.
    - An undefined value is never replaced by zero, and the ratio is never clipped.

## 5. Synthetic shift families and severity levels

From [PROTOCOL.md:131-139](PROTOCOL.md), identical to `shifts.PARAMETERS` ([shifts.py:24-32](../src/lightshift/shifts.py)):

| Family | Role | Parameter | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|---|
| brightness | test family | PIL Brightness factor | 0.8 | 0.6 | 0.4 |
| gamma | test family | exponent on [0, 1] | 1.35 | 1.70 | 2.05 |
| contrast | test family | PIL Contrast factor | 0.8 | 0.6 | 0.4 |
| temperature | test family, **colour only** (refused on greyscale) | gains (R, G, B) | (1.09, 1, 0.86) | (1.18, 1, 0.72) | (1.27, 1, 0.58) |
| shade | test family | horizontal gain left → right | 0.77 → 1 | 0.54 → 1 | 0.31 → 1 |
| blur | **limit family, reported separately** | Gaussian radius (px) | 1 | 2 | 3 |
| perspective | **limit family, reported separately; moves pixels** | coefficient / width | 0.18 | 0.36 | 0.54 |

- Deterministic: `apply_shift` uses no random number ([shifts.py:64](../src/lightshift/shifts.py)). The 5 seeds concern the split and the coreset only (§9).
- `apply_shift` refuses temperature on any image whose 3 channels are identical (`is_greyscale`, [shifts.py:55-71](../src/lightshift/shifts.py)). The pilot also skips temperature at the category level for grid, screw and zipper, and logs it. Under D1 (VisA, colour objects) no pilot object is expected to be greyscale. The Stage 6 preflight checks this per object, and `apply_shift` stays the run-time guard.
- **Transformation order (D18, AMENDED — delegated reviewer).** The blur radius is defined in **canonical model-input pixels**, after the agreed resize and crop. Documented order:
  - Image: load → convert to RGB → Resize(256) on the short side → CenterCrop(224) → shift (`apply_shift` on the 224 × 224 PIL image) → ToTensor → Normalize (ImageNet).
  - **R1, APPROVED WITH REFINEMENT — delegated reviewer:** every shift operator is applied after the deterministic resize and crop, to the canonical 224 × 224 model input.
    - The 224-pixel unit applies to the **spatial** parameters. The blur radius is 1, 2 and 3 px of the 224-pixel image. The perspective displacement is also measured on it: `apply_shift` uses coefficient / width, so the right edge moves by 224 · c / (1 + c) px, about 34.2, 59.3 and 78.5 px at the three levels (computed from [shifts.py:79-85](../src/lightshift/shifts.py)).
    - The other parameters keep their own units: the brightness and contrast factors, the gamma exponent, the temperature gains and the shade gains. The shade gain profile spans the 224-pixel width.
    - The ruling also names noise. Protocol v2.2 has no noise family, and none is added.
    - Reason kept from revision 4: one order for all families. Also, PIL Contrast uses the mean grey level of the image it is given, so cropping after the shift would change the contrast shift.
  - Mask, using the pilot mask pipeline (R3, R4; never shifted):
    1. Load the raw mask.
    2. Record its mode and value set, and convert it to a binary defect mask by a supported encoding (§18 D20).
    3. Resize(256) on the short side with **nearest-neighbour** interpolation.
    4. CenterCrop(224), then convert to a tensor.
  - No test family and no blur level moves pixels. Perspective moves pixels and has no mask metric (§3.5).
  - The pilot mask pipeline is a new, opt-in transform. The Milestone 2 `mask_transform` stays unchanged for the gate. It uses the default bilinear Resize, then counts a pixel as defective only if its value is 1 after an integer cast ([patchcore.py:114-119](../src/lightshift/patchcore.py), [reproduce_patchcore.py:135, 149](../experiments/reproduce_patchcore.py)). The pilot's pixel metrics therefore do not use the gate's mask rule (C7).
  - Original files are never written.
  - This departs from the v1 order (shift before resize, `experiments/build_features.py:42`). PROTOCOL.md §5 gives the parameters but no order and no pixel grid, so no frozen value changes.
  - At this scale the blur levels are 1, 2 and 3 px on a 224-pixel side, as named. Under the v1 order they would have shrunk to under 1 px on large images (§18 D18).
- Each output row logs `shifts.describe(family, level)`.
- **Visual check, a pending pre-freeze step (D11, APPROVED).** [PROTOCOL.md:141](PROTOCOL.md) says levels that erase a defect are removed after a visual check at the highest level "before the protocol is frozen" ([chunk06.md:99](chunk06.md)). v2.1 and v2.2 were frozen, but **no record of this check exists** in VERIFICATION.md.
  - Under D21 the check reads benchmark images. It can therefore only take place in the Stage 6 preflight, after the supervisor's written confirmation and the OSF registration.
  - Flagged levels are **retained** in the pilot, and the pre-declared sensitivity analysis is reported.
  - Status: **NOT DONE**. The check is not called complete until the delegated reviewer has inspected the actual evidence (§18 D11).
  - Removing a level from the main study would change the frozen protocol and needs v2.3 (C4).

## 6. Pilot categories (Gap 2): D1 and D2 APPROVED

Authoritative rule: "Run the pilot on categories kept out of the final analysis, then freeze and timestamp the thresholds" ([chunk03.md:21](chunk03.md)). This is a chunk recommendation. The frozen protocol has no pilot-category rule.

Facts that constrain the choice:
1. The frozen main comparison (B2 + B3 vs B3 only) uses **MVTec AD + synthetic shifts, 15 categories** ([PROTOCOL.md:68](PROTOCOL.md); [AUDIT.md:47](AUDIT.md), W8 "all 15 categories"), and P15 says all categories are reported. *Correction to revision 1:* QR1 and QR2 are **not** part of that main comparison (§2, key finding). Keeping MVTec pilot categories out of a later *confirmatory QR1/QR2 test* would therefore not change the frozen protocol; dropping them from the main comparison would, and is not proposed.
2. **Conflict with P21.** `require_frozen_selection` is documented as "call at the start of every M2AD **or MVTec AD** evaluation script" ([config.py:134-135](../src/lightshift/config.py); [protocol_v2.2.toml:36-45](../configs/protocol_v2.2.toml)). The VisA selection is NOT RUN and comes after B2/B3. Read literally, any MVTec AD pilot evaluation is refused until then. PROTOCOL.md P21 itself says "before any M2AD run". The spirit of the rule (no selection on the final test) arguably does not concern a vanilla pilot that selects nothing, but the written rule does. **D2, APPROVED:** the pilot uses VisA, so no MVTec AD image is evaluated. The frozen MVTec selection rules are not bypassed, and the wording discrepancy is recorded for future clarification (C2).
3. VisA is the **development** dataset ([datasets.toml](../configs/datasets.toml) `role`), is not in the main comparison, was downloaded and verified (`results/datasets/visa_check.json`, [VERIFICATION.md:114](VERIFICATION.md)), and has more test normals (50–101 per object).

| Option | For | Against |
|---|---|---|
| A. MVTec screw, pill, capsule | same images as the gate; greyscale (screw) and colour; matches the handover | P21 conflict; not held out (or v2.3 to drop them from the main comparison); 23–41 test normals per category |
| B. VisA objects (development set), chosen by a rule fixed in advance | held out from the final analysis by construction; no P21 conflict; more test normals | not the gate images; large training sets (450–905 normals) give much bigger banks (§11), so only the 450-image objects (cashew, chewinggum, fryum, pipe_fryum) look feasible on this machine (estimate). Choosing by feasibility is a design choice to approve; no greyscale object, so the 4-point case is not exercised |
| C. Other MVTec categories | MVTec | same P21 and held-out problems as A |

One more drawback of B, found in revision 2: VisA images are generally not square. Their exact sizes are not measured: under D21 that reads images, so it belongs to the Stage 6 preflight. The Milestone 2 transform, Resize(256) on the short side then CenterCrop(224), cuts the sides off, and may cut defects off with them (D20).

**D1, APPROVED — delegated reviewer:** option **B**. This is a VisA development pilot on cashew, chewinggum, fryum and pipe_fryum. Capsules is added only if a resource check passes that is completed before any outcome is observed (the Stage 4 synthetic test, §18 D1). The fallback A′ is not used.

## 7. Data groups (Gap 7)

### 7.1 What the protocol says

[PROTOCOL.md:101](PROTOCOL.md) lists four required groups (bank, correction, calibration, test) and calls `source_calibration` **optional**. The table at [PROTOCOL.md:103-107](PROTOCOL.md) gives MVTec AD columns Bank / Source calibration / Target pool / Test. Correction and calibration are drawn from the target pool in each draw. `splits.REQUIRED_GROUPS` matches the text ([splits.py:22-23](../src/lightshift/splits.py)).

For Milestone 3 (vanilla, fixed source threshold), the groups actually needed are: **bank, source_calibration, target_pool, test**. `source_calibration` is **required** here, because it gives the fixed source threshold. Correction and calibration are not drawn (B2 and B3 belong to the next milestone). `check_manifest` allows a shortened `require` for pool-based manifests ([splits.py:66-70](../src/lightshift/splits.py)).

| Group | MVTec AD (protocol table) | Used in Milestone 3 for |
|---|---|---|
| bank | remaining training normals | memory bank; μs, σs (unshifted) |
| source_calibration | 20 training normals | fixed source threshold (§8) |
| target_pool | 80 training normals, shifted | μt (D5); kept aside so the next milestone uses the same split |
| test | official test set, shifted | AUROC, AU-PRO, BA, FPR, recall |

Clarification: in Milestone 3, `source_calibration` is required, and correction and calibration are not drawn. If written into PROTOCOL.md, it would need a new version (v2.3, [PROTOCOL.md:24](PROTOCOL.md)).

**D10, APPROVED WITH CONDITION — delegated reviewer:** the clarification lives in this plan, and no v2.3 is made now. Condition: it clarifies the existing groups without changing their **membership** (group sizes, source folders, the split rule of §7.3) or their **provenance**. Condition status: met by the wording above, which changes neither. The Stage 3 tests assert group sizes, source folders and disjointness, so the implementation is checked against the condition.

### 7.2 Bank size and comparability with the gate

Training counts derived from the gate banks: 1 % of N × 784 patches gives 2,508 / 2,093 / 1,716 ([VERIFICATION.md:166](VERIFICATION.md)), which matches N = 320 (screw), 267 (pill), 219 (capsule). Under D1 no MVTec AD image is used in Milestone 3, so this table is kept for the record only and is not checked.

| Category | Gate bank (all training) | Milestone 3 bank (training − 100) | Patches before coreset | 1 % coreset |
|---|---|---|---|---|
| screw | 320 images, 2,508 patches | 220 images | 172,480 | 1,724 |
| pill | 267 images, 2,093 | 167 images | 130,928 | 1,309 |
| capsule | 219 images, 1,716 | 119 images | 93,296 | 932 |

Milestone 3 reference AUROCs are **not comparable to the gate**: the bank is 31–46 % smaller, built from other images, and averaged over 5 split seeds instead of seed 0 with all images ([PROTOCOL.md:125](PROTOCOL.md)). A lower reference AUROC is expected and is not a reproduction failure. For VisA, bank = training − 100 (350 to 805 images).

VisA objects of the recommended list (§18 D1), counts from [datasets.toml](../configs/datasets.toml) `[visa.counts]` (verified against `split_csv/1cls.csv`):

| Object | Train normals | Bank (− 100) | Patches before coreset | 1 % coreset | Test normal / anomalous |
|---|---|---|---|---|---|
| cashew | 450 | 350 | 274,400 | 2,744 | 50 / 100 |
| chewinggum | 453 | 353 | 276,752 | 2,767 | 50 / 100 |
| fryum | 450 | 350 | 274,400 | 2,744 | 50 / 100 |
| pipe_fryum | 450 | 350 | 274,400 | 2,744 | 50 / 100 |
| capsules (conditional, D1) | 542 | 442 | 346,528 | 3,465 | 60 / 100 |

The patch counts assume 784 patches per image (28 × 28 grid at 224 px), as in the gate. On VisA one false alarm moves BA by 1 / (2 × 50) = 1.0 point (0.83 for capsules).

### 7.3 Leakage prevention

- Scene = original image ([protocol_v2.2.toml:67](../configs/protocol_v2.2.toml)). Scene IDs must be the full relative path (for example `train/good/000.png` and `test/scratch_head/000.png`), because MVTec file names repeat across folders.
- Training scenes are split with `split_scenes({"source_calibration": 20, "target_pool": 80}, seed, rest="bank")`. Test = official test folders. `check_disjoint` and `check_manifest` run on the union, and the manifest is saved.
- Every threshold comes from `conformal_threshold` on source-calibration scores only; no label is read. This is covered by the leakage test `test_thresholds_ignore_test_labels`.
- Test labels are used only for AUROC, AU-PRO, BA, FPR, recall and the diagnostic oracle threshold.
- μt never uses test images (D5).
- Manifests are built from the VisA split CSV in Stage 6, not earlier. **R2, APPROVED:** reading VisA split CSVs, file names, labels or annotation metadata is real-data access. It is allowed only after the supervisor's written confirmation and the OSF registration.
- Pilot analysis choices are frozen and registered on OSF before the first access to any benchmark image or mask (D21, §13).

### 7.4 VisA licence, attribution and modifications (R8, APPROVED WITH CONDITIONS)

- **Licence.** According to the delegated reviewer, the original Amazon Science repository and the AWS Open Data Registry identify VisA as **CC BY 4.0**. The repository already records CC BY 4.0, with the registry link https://registry.opendata.aws/visa/ ([chunk04.md:24](chunk04.md); [chunk10.md:96](chunk10.md)). Claude has not read the licence text itself.
- **Metadata discrepancy.** A third-party licence description in Anomalib conflicts with these sources, as reported by the reviewer. It is recorded here as a metadata discrepancy (C11). The conflicting text is not quoted, because it was not read in this session. The primary sources take precedence.
- **Attribution**, in the report and with any shared evidence:
  - the VisA dataset and its paper (Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022);
  - the licence (CC BY 4.0) with its reference;
  - the registry link.
  - The exact citation is checked against the sources when the report is written.
- **Modifications**, listed with every derived image or figure:
  - resized to 256 on the short side and centre-cropped to 224 × 224;
  - synthetic shifts (§5), with their family and level;
  - masks binarized by the recorded encoding, resized with nearest-neighbour interpolation and cropped;
  - contact sheets add mask outlines and are downscaled for layout.
- **Sharing.** Only the minimum evidence needed for review is shared: the D11 contact sheets of the fixed sample, and the crop-check tables, which hold counts only. The dataset is never shared in bulk, and no raw file is sent. The user sends the evidence; Claude does not.

## 8. Threshold and calibration procedure

- Fixed source threshold per split seed: `conformal_threshold(scores of the 20 unshifted source-calibration normals, α = 0.10)`. That is the k-th smallest score with k = ⌈21 × 0.9⌉ = 19 ([conformal.py](../src/lightshift/conformal.py); P1, P2). It is computed once per seed and used unchanged under every shift.
- Image score = maximum patch score (squared L2, k = 1), as in the gate ([patchcore.py:27-32](../src/lightshift/patchcore.py)). No normalisation over the test set ([chunk06.md:23](chunk06.md)).
- No B3 recalibration on target images (next milestone).

## 9. Random seeds

- Split and coreset seeds: [0, 1, 2, 3, 4] ([protocol_v2.2.toml:66](../configs/protocol_v2.2.toml), P14). Proposed: one seed `s` drives both `split_scenes(…, seed=s)` and `fix_seeds(s)` before the coreset, as the gate did. **D14, APPROVED.**
- Shifts use no random number (§5).
- Test features do not depend on the seed (eval mode, fixed weights): extract them once per (image, condition) and score them against the 5 seed banks.

## 10. Statistical analysis and bootstrap design (Gap 3), D4 APPROVED WITH CONDITIONS

The protocol defines its intervals for FPR and recall: cluster bootstrap over scenes per category, and a two-stage bootstrap (categories, then scenes) overall, 10,000 resamples ([PROTOCOL.md:118-123](PROTOCOL.md); [protocol_v2.2.toml:85-95](../configs/protocol_v2.2.toml)). **It does not specify the resampling unit for ρ.** Not invented here; options for review:

| Option | Resamples | Captures | Limits |
|---|---|---|---|
| ρ-1 (adopted, D4) | per category: test scenes (each original test image with all its shifted versions together) and target-pool scenes, independently; recompute AUROC drops, drifts and ρ. Overall: two-stage (categories, then scenes) | sampling noise of test and pool images; consistent with §4.2 | not the choice of families; with 3 categories the category stage is weak |
| ρ-2 | categories only (`bootstrap_ci` on per-category mean ρ) | between-category spread | 3 units give an almost meaningless interval |
| ρ-3 | seeds | coreset and split variability | seeds are not a sample of a population |

**D4, APPROVED WITH CONDITIONS — delegated reviewer.** Option ρ-1, with three conditions:
1. **The resampling unit is the image**: test images and target-pool images.
2. **Pairing is preserved across conditions.** A drawn test image comes with its reference version and all its shifted versions, and the same draw serves all 5 seeds. A drawn pool image comes with all its conditions.
3. **Spatial positions are never treated as independent inferential samples.** They are summed within each image (per-image channel sums, §11) before any resampling, so an image's positions always move together.

Condition status: written into this plan. Each condition is met only once implemented and covered by a Stage 3 fake-data test. The test asserts that one resample uses the same image IDs in every condition and seed, and that its unit is the image.

Also in the plan:
- QR2 losses and SCR: per object, the same image-level bootstrap over test images, with the same image resampled jointly in the reference and shifted conditions. Overall: two-stage. Replicates in which the SCR is undefined follow R7 (§4.1).
- FPR at the source threshold: exact Clopper-Pearson interval with the LOW SAMPLE flag. Every per-object FPR on VisA will be flagged (50–60 test normals; 865 needed, [PROTOCOL.md:115](PROTOCOL.md)).
- Seed spread reported separately (5th–95th percentile or min–max over 5 seeds), not mixed into the confidence interval.
- No p-value-based claim from 4–5 objects. The two-sided Wilcoxon signed-rank minimum p is 0.125 with 4 and 0.0625 with 5 (0.25 with 3, [chunk05.md:82](chunk05.md)).

## 11. Resource requirements and execution gate

Measured context: the gate peaked at 2,898 / 2,460 / 2,138 MB working set and 3,859 / 3,383 / 3,062 MB committed (screw / pill / capsule), with paging during screw ([VERIFICATION.md:166](VERIFICATION.md); [MILESTONE2_FINAL_REPORT.md:90-91](MILESTONE2_FINAL_REPORT.md)). Snapshot on 30 December 2026, 09:21 UTC, with the editor and browser open: RAM free 1.93 GB of 14.83 GB, commit available 2.80 GB, C: free 14.77 GB. **At that moment even the gate would not have fitted without paging.**

Estimates (not measured; float32 unless stated):

| Item | Size | Plan |
|---|---|---|
| PatchCore embedding, one image | 784 × 1024 × 4 B = 3.2 MB | streamed, never cached on disk |
| Caching all test embeddings | screw 160 × 19 conditions ≈ 9.8 GB; pill 167 × 22 ≈ 11.8 GB; capsule 132 × 22 ≈ 9.3 GB | **not feasible** on 14.8 GB free; not needed |
| Bank features before coreset, one seed | screw 0.71 GB, pill 0.54 GB, capsule 0.38 GB; VisA 350-image objects ≈ 1.12 GB; 805-image objects ≈ 2.6 GB | one seed at a time; peak estimated at ≈ 2–3 × this (gate ratio) |
| 5 coreset banks | screw 5 × 1,724 × 4 KB ≈ 35 MB | all in memory while scoring |
| Per-image channel sums and sums of squares, float64 | 1,536 channels × 2 × 8 B ≈ 25 KB per (image, condition) | saved; allows exact μ, σ for any seed's groups and the pool bootstrap |
| Patch-score grids | 28 × 28 × 4 B ≈ 3 KB per (test image, condition, seed): screw ≈ 47 MB | saved; maps are recomputed from them exactly for AU-PRO (deterministic) |
| Forward passes per category | test (160 × 19 to 167 × 22) + pool union (≈ 245 images × conditions) + banks: ≈ 10⁴ | time **unknown**: the gate took 290 s for 480 screw images including the coreset and paging; must be measured |

Sequential processing (one category, one seed bank at a time; test features streamed and scored against all 5 banks) keeps the frozen design: no seed, image, category or family is dropped.

Estimates for the recommended VisA list (revision 2; all **unmeasured**, scaled linearly from the screw gate: 1.03 GB of bank features gave a 2.90 GB peak working set and a 3.86 GB peak committed):

| Object | Bank features | Peak working set (est.) | Peak committed (est.) | Forward passes (est.) |
|---|---|---|---|---|
| cashew, fryum, pipe_fryum, chewinggum | 1.12–1.13 GB | ≈ 3.2 GB | ≈ 4.2 GB | test 150 × 22 = 3,300; pool union ≈ 281 × 22 ≈ 6,200; banks 5 × 350 = 1,750; total ≈ 11,000 |
| capsules (conditional) | 1.42 GB | ≈ 4.0 GB | ≈ 5.3 GB | test 160 × 22 = 3,520; pool union ≈ 298 × 22 ≈ 6,600; banks 5 × 442 = 2,210; total ≈ 12,300 |

- "Pool union" is the expected number of distinct images in the 5 target pools: N × (1 − (1 − 80/N)⁵).
- With the 1.25 margin of D12, the four core objects need **≈ 5.3 GB of commit available**. The 30 December snapshot had **2.80 GB**, so other programs must be closed before Stage 6.
- A memory-lean bank build could lower the peak by about one bank-size: write features into a preallocated tensor instead of a list followed by `torch.cat`. It must be shown, on fake data, to give bit-identical features and coreset indices to `PatchCore.fit` (D12).
- Total time is unknown. At an assumed 0.15–0.3 s per forward pass, about 45,000 (core) to 57,000 (with capsules) passes would take 2–5 h, plus image decoding, shifts (on 224 × 224 images under D18) and AU-PRO. The Stage 4 synthetic test measures the time per forward pass.

Resource gate (**D12, APPROVED — delegated reviewer**):
1. **Stage 4, synthetic memory test.** The pilot code path runs on synthetic images generated in memory, with random weights.
   - It uses the real tensor shapes (224 × 224 model input) and the real group sizes of the largest candidate object: capsules (bank 442), then chewinggum (bank 353). The sizes come from `datasets.toml`, not from the dataset. These counts are already recorded in the repository, and the test opens no VisA file, CSV or metadata (R2).
   - It reads no benchmark image or mask, computes no metric, and its scores are discarded.
   - It measures the peak working set, the peak committed memory and the time per forward pass with the Milestone 2 sampler.
   - Decoding one original image adds tens of MB at most, small next to the 1.1–1.4 GB bank. The real image sizes are not read before Stage 6, so the synthetic decode step uses an assumed resolution, stated in the Stage 4 report as an assumption.
2. **Before each object's real run (Stage 6):** commit available ≥ 1.25 × the measured peak committed. The pagefile's potential maximum is not counted (same rule as the BatchNorm diagnostic). Disk gate (**R6, APPROVED**): the available space on the output volume, the volume that holds `outputs/milestone3/`, must be at least the projected outputs + 5 GB.
3. If the check fails: report **BLOCKED — resource constraints**. Closing other programs and checking again is allowed. Reducing seeds, images, objects, families or batch logic to pass is never allowed.

Status of the synthetic test: **NOT RUN**.

## 12. Real-lighting dependency (Gap 1): BLOCKED

- The week-5 checkpoint is "a drop of at least 3 AUROC points, or FPR at least doubled, **under real lighting**; otherwise reformulate the QR" ([chunk08.md:108](chunk08.md); [AUDIT.md:66](AUDIT.md) "synthetic **and** real lighting"). The 3 points and "doubled" are chunk08 proposals ([chunk08.md:116](chunk08.md)).
- **M2AD is blocked by the frozen protocol** until the gate passes **and the VisA selection is frozen** (M11, [PROTOCOL.md:169](PROTOCOL.md); `require_m2ad_unblocked`). The selection comes after B2/B3. So the chunk08 calendar (real lighting at week 5) and protocol v2.2 conflict: even with the data, M2AD cannot be used in Milestone 3. M2AD is also not downloaded, and not allowed on C:.
- MVTec AD 2 is not downloaded (needs licence acceptance and authorization). Its public test part has at most 12 normal images per lighting ([chunk03.md:73](chunk03.md)).
- **Can be validated:** degradation, drift and the ranking/calibration split under **controlled synthetic** photometric shifts, on the chosen categories.
- **Cannot be validated:** anything about real lighting, including the chunk08 checkpoint.
- Novelty: the ranking/calibration split under synthetic shifts is already published for PatchCore ([chunk10.md:16](chunk10.md), Efe & Temizel 2026). The synthetic pilot is a diagnostic and replication step; the project's stated contribution is under real lighting ([chunk10.md:107](chunk10.md)).
- Status: **real-lighting part BLOCKED**, until the supervisor decides on the data (MVTec AD 2 public part, or an M11 amendment) and it is authorized and downloaded.

## 13. Preregistration (Gap 8): NOT DONE

- Requirement: deposit the six hypotheses with numeric criteria and the one main comparison on OSF or Zenodo, or email them to the supervisor, for a date given by someone else; a Git date alone is not proof ([chunk06.md:72-76](chunk06.md); [chunk06.md:123](chunk06.md)). Timing per chunk08: "Hypotheses frozen and deposited" at the end of the pilot week, i.e. **after the pilot, before the main experiments** ([chunk08.md:71](chunk08.md), [chunk08.md:108](chunk08.md)).
- Evidence found: **none.** No hypotheses file in the repository; [VERIFICATION.md:74](VERIFICATION.md) = NOT RUN; [AUDIT.md:72](AUDIT.md) = missing.
- Proposal (stricter than the spec): before the first real-data pilot run, commit the frozen version of this plan, including the analysis choices D3–D9 and the analysis code commit, record its SHA-256, and **email it to the supervisor** (revision 1 wording; **superseded by D19**: the independent timestamp is an OSF registration, and the email is optional extra documentation). After the pilot, deposit the final six hypotheses as the spec requires.
- Revision 2: the delegation of decisions (S6) does **not** provide an independent date. An AI review leaves no third-party timestamp. The freeze still needs an email to the supervisor, or an OSF or Zenodo deposit (D19).
- Revision 3, D19 **APPROVED — delegated reviewer**: the independent timestamp is an **OSF registration or deposit**, made before the relevant real-data experiments. An email to the supervisor may add documentation but does not replace OSF. **Status: NOT DONE.** No registration exists, and none is claimed. Which experiments count as "relevant" is D21.
- Revision 4, **D21 APPROVED — delegated reviewer**:
  - The OSF registration and the supervisor's written confirmation must **both** precede the first access to, or processing of, any benchmark image or mask. That includes the visual check, the crop check, the target statistics and the scoring. Stage 5 therefore comes before Stage 6.
  - The registration records the frozen plan, its SHA-256 and the analysis-code commit.
  - After the registration, the plan may still change before any outcome, for example after a preflight STOP in Stage 6. Any such change is recorded as a dated update of the OSF registration before the pilot run.
  - The chunk08 deposit of the six confirmatory hypotheses after the pilot is separate and still required.
  - **Status: NOT DONE.**

## 14. CI legacy-script issue

- Workflow `.github/workflows/verify.yml`, triggered `on: [push, pull_request]`, one job `test`: pip install, editable install, `python -m unittest discover -s tests -t . -v`, then **one step** running `evaluate_pilot.py`, `summarize_categories.py`, `paired_tests.py`, `lighting_drift.py`, `grid_calibration_study.py` and `make_report.py`. Any push of `milestone-3-pilot` runs it.
- These scripts belong to the v1 study. They come from the first commit `733f2c4` (bottle pilot, α = 5 %, old PatchCore; [AUDIT.md:74-79](AUDIT.md)), and `lighting_drift` and `drift_localization` use another drift index.
- They **write tracked files**: `results/pilot/comparison.csv`; `results/multicategory/{multicategory_summary,recall_by_defect}.csv`; `results/stats/{paired_tests,lighting_drift}.csv`; `results/grid_sensitivity/b3/{pool_scores,threshold_distribution,summary}.csv`; `docs/Rapport_LightShift_PatchCore.pdf`. They do not touch `results/reproduction/` or `results/diagnostics/`.
- In CI the writes stay on the runner. The step passes if the scripts do not crash; nothing compares the regenerated files with the committed ones, so it **does not prove that the archived results reproduce**. The only such check was done once by hand ([VERIFICATION.md:43](VERIFICATION.md)).
- Run locally, they rewrite those files. The PDF bytes change on every run (`PdfPages` metadata sets Title and Author but no fixed CreationDate), so git would show a modified PDF.
- Revision 2 proposal, **superseded**: rename the step and add `git diff --exit-code -- results/` after it. The reviewer rejected this approach (D13), because the scripts would still regenerate tracked outputs.
- **D13, APPROVED — delegated reviewer** (revision 3). The workflow is not edited in this stage:
  1. **Mandatory CI stays non-mutating.** `verify.yml` keeps only steps that write no tracked file: install and `python -m unittest discover -s tests -t . -v`. Milestone 3 code is tested there on tiny fake data with random weights. Milestone 3 experiments never run in CI (no dataset there).
  2. **Legacy v1 reporting is separated** from mandatory CI. Preferred: a separate, explicit workflow, for example triggered by hand (`workflow_dispatch`), that writes every output to an isolated temporary directory and then compares those outputs with the committed files. It never writes to the tracked paths.
  3. Not adopted: running the scripts in place and then `git diff --exit-code`.
- Consequences for the implementation stage:
  - Today the six scripts write to fixed paths from `lightshift.paths`. Three accept a location argument: `evaluate_pilot.compare(directory=…)` (reads and writes in the same directory, so its inputs would have to be copied there), `summarize_categories.main(pilot_dir=…, multi_dir=…)` and `make_report.report(destination=…)`. Three do not: `paired_tests.run()`, `lighting_drift.main()` and `grid_calibration_study.analyze()`, which writes to the module constant `OUT`. Isolated output directories therefore need a small change to each script, with the default behaviour unchanged, or the separate workflow must run on a throw-away copy of the checkout.
  - The PDF cannot be compared byte for byte (no fixed CreationDate). The comparison covers the CSVs.
  - [VERIFICATION.md:43-45](VERIFICATION.md) and later CI rows describe the six-step workflow; they get a dated update when the change is made, and their history is kept.
  - Legacy scripts are never run locally on a milestone branch.

## 15. Acceptance criteria (D15 APPROVED; criteria D8, D9)

| Level | Criterion | Status rule |
|---|---|---|
| Synthetic pilot execution | every planned cell run, or reported NOT RUN with its reason; raw outputs saved; manifests pass the leakage checks; the metrics recomputed independently from raw scores match the reported ones; tests pass | PASS / FAIL / PARTIAL |
| QR1 hypothesis, primary (image AUROC drop) | mean ρ ≥ 0.5, per layer (D9: **exploratory operational criterion, not statistical proof**) | PASS = criterion met; FAIL = not met. A FAIL means "hypothesis not supported", **not** a milestone failure. Neither status is a statistical test |
| QR1, secondary (AU-PRO at 0.30 drop, D7) | the same criterion, its own conclusion, never merged into the primary one | as above |
| QR2 hypothesis | SCR ≥ 0.50 for brightness **and** for gamma (D8, D9: exploratory operational criterion, not statistical proof) | PASS if both SCR are defined and ≥ 0.50; FAIL if both are defined and at least one is < 0.50; PARTIAL if the SCR is undefined for brightness, gamma or both (count given, with the verdict on any defined family) |
| Real-lighting checkpoint | chunk08: ≥ 3 AUROC points or FPR doubled under real lighting | **BLOCKED** |
| Milestone 3 overall | **D15, APPROVED:** PARTIAL at best while the real-lighting evaluation is blocked | PARTIAL if the synthetic execution is PASS; FAIL if it is FAIL |

Applying chunk08's "≥ 3 points or FPR doubled" to synthetic shifts would be a new rule. Under D15, synthetic degradation is reported descriptively, without a pass mark (flags in §18 D15).

## 16. Risks and decisions

"Reviewer" means ChatGPT under the delegation S6 (§0), as reported by the user. Decision statuses follow the provenance legend at the top of this file.

Revision 4: **every decision D1–D22 has been taken by the delegated reviewer, and none is confirmed by the supervisor in writing.** Revision 5: the implementation points R1–R8 (§18.1) are also decided by the delegated reviewer. Revision 6: the two readings V1 and V2 (§18.2) are decided as well. No item remains open. All decisions below were relayed by the user on 30 December 2026.

| # | Decision | Decision taken (details in §18) | Who decided | Status |
|---|---|---|---|---|
| D1 | Pilot dataset and categories | VisA development pilot: cashew, chewinggum, fryum, pipe_fryum. Capsules only after a resource check completed before any outcome is observed (Stage 4 synthetic test) | reviewer | **APPROVED — delegated reviewer**. Capsules decision: NOT TAKEN (Stage 4) |
| D2 | P21 and MVTec AD | VisA pilot, so no MVTec AD evaluation. P21 wording discrepancy documented for future clarification (C2). Frozen MVTec selection rules not bypassed | reviewer | **APPROVED — delegated reviewer** |
| D3 | ρ aggregation over seeds | mean over seeds first, then Spearman ρ; per-seed ρ reported as a spread | reviewer | **APPROVED — delegated reviewer** |
| D4 | Bootstrap unit | image-level resampling of test and target-pool images; pairing preserved across conditions; spatial positions never independent inferential samples | reviewer | **APPROVED WITH CONDITIONS — delegated reviewer**. Conditions: written into §10; met only once implemented and tested (Stage 3) |
| D5 | μt source | statistics from shifted target-pool normals; no label, no test leakage | reviewer | **APPROVED — delegated reviewer** |
| D6 | Drift features | raw layer2 / layer3 feature maps; spatial positions are descriptive observations only | reviewer | **APPROVED — delegated reviewer** |
| D7 | Outcomes | image AUROC primary; AU-PRO at 0.30 secondary, with a separate conclusion; no AU-PRO for perspective | reviewer | **APPROVED — delegated reviewer** |
| D8 | QR2 ratio | **signed contribution ratio** (SCR) = Σ calibration loss / Σ BA loss per family; computed only when the mean BA loss ≥ 0.05; numerator and denominator reported separately; no clipping; values above 1 (negative ranking contribution) explained | reviewer | **AMENDED — delegated reviewer**. Bootstrap replicates: R7 (APPROVED WITH CONDITION) |
| D9 | Numeric criteria | ρ ≥ 0.5 per layer; SCR ≥ 0.50 for brightness and gamma; exploratory operational criteria, not statistical proof | reviewer | **APPROVED WITH CONDITIONS — delegated reviewer**. Conditions: written into §3.1 and §15; also to appear in the report |
| D10 | Groups clarification | clarify the existing groups (§7.1) without changing membership or provenance; no v2.3 now | reviewer | **APPROVED WITH CONDITION — delegated reviewer**. Condition: met by the §7.1 wording; checked by Stage 3 tests |
| D11 | Visual check | flagged severity levels retained; pre-declared sensitivity analysis reported; check not called complete until the reviewer has inspected the actual evidence | reviewer | **APPROVED — delegated reviewer**. Check: **NOT DONE**. Licence, attribution and minimum sharing: R8 (APPROVED WITH CONDITIONS) |
| D12 | Resource gate | synthetic memory test (Stage 4); commit available ≥ 1.25 × the measured peak committed before each real run; otherwise BLOCKED | reviewer | **APPROVED — delegated reviewer**. Test: **NOT RUN**. Disk gate on the output volume: R6 (APPROVED) |
| D13 | CI legacy step | mandatory CI non-mutating (unittest only); legacy v1 reporting in a separate explicit workflow with isolated temporary outputs; no in-place `git diff` check | reviewer | **APPROVED — delegated reviewer** (revision 3); not implemented |
| D14 | Seeds | one seed controls both split and coreset selection | reviewer | **APPROVED — delegated reviewer** |
| D15 | Status rules | as §15; Milestone 3 is PARTIAL at best while the real-lighting evaluation is blocked | reviewer | **APPROVED — delegated reviewer** |
| D16 | Decision record | dated written confirmation from the supervisor of S1–S5 and of the delegation S6, before any real-data work (D21: before Stage 6); no claim of supervisor approval of individual decisions without written evidence | reviewer; the confirmation itself is the supervisor's | **APPROVED WITH CONDITION — delegated reviewer** (revision 3). Condition: **NOT MET** |
| D17 | Large outputs | outside Git: large outputs, feature banks, caches, raw experimental artifacts. In Git: code, configurations, manifests, hashes, concise results summaries. Scope settled by D22 | reviewer | **APPROVED — delegated reviewer** (revision 3) |
| D18 | Transformation order and blur scale | blur radius defined in canonical model-input pixels, after the agreed Resize(256) and CenterCrop(224); transformation order documented (§5) | reviewer | **AMENDED — delegated reviewer**. Every family after the crop; spatial parameters in 224-pixel units: R1 (APPROVED WITH REFINEMENT) |
| D19 | Independent timestamp and AI-use record | OSF registration or deposit before the relevant real-data work (D21: before Stage 6); an email to the supervisor may add documentation; no claim of registration before it exists | reviewer; the registration itself is the user's action | **APPROVED — delegated reviewer** (revision 3). Registration: **NOT DONE** |
| D20 | VisA crop | mask-only crop check first; a defect is completely cropped if a previously nonempty mask becomes empty after cropping; per-object counts and percentages; STOP if more than 5 % are lost | reviewer | **APPROVED WITH CONDITIONS — delegated reviewer**. Check: **NOT DONE**. Mask encoding: R3 (AMENDED). Comparison immediately before and after the crop, nearest-neighbour masks: R4 (APPROVED WITH REFINEMENT). Denominator: V1 (APPROVED) |
| D21 | Scope of real-data work | any access to or processing of benchmark images or masks counts, including visual checks, crop checks, target statistics and scoring; the supervisor's written confirmation **and** the OSF registration both precede the first such operation | reviewer | **APPROVED — delegated reviewer**. Includes split CSVs, file names, labels and annotation metadata: R2 (APPROVED) |
| D22 | Per-image score tables | compact per-image score tables required to reproduce the metrics stay in Git; large feature banks, caches and bulky intermediate outputs stay outside Git, with hashes and locations recorded | reviewer | **APPROVED — delegated reviewer**. Exact list: R5 (APPROVED WITH CONDITION). Drift statistics: V2 (APPROVED WITH REFINEMENT) |
| V1 (rev. 6) | Crop-loss denominator (R4, D20) | per object, crop_loss_percent = masks_emptied_by_crop / masks_nonempty_before_crop × 100. The percentage over all originally defective images is reported separately. STOP if strictly more than 5 %. Resize-induced loss is reported separately and is not in the numerator. *Rationale:* the denominator counts only the masks that the crop can lose, so the rule measures the crop alone and is the stricter reading | reviewer | **APPROVED — delegated reviewer** (30 Dec 2026) |
| V2 (rev. 6) | Drift statistics in Git (R5, D22) | compact sufficient statistics kept in Git: at minimum μs, σs and μt per object, seed, layer, channel and shift condition, plus any other sufficient statistic of the final drift equation. No per-image feature vector, feature bank or bulky tensor goes in Git. *Rationale:* every reported drift can then be reconstructed from Git alone, while the bulky inputs stay outside Git (D17) | reviewer | **APPROVED WITH REFINEMENT — delegated reviewer** (30 Dec 2026) |

Main risks:
- low power of the 4–5-point correlations (§3.2);
- BA noise from few test normals (§4.1);
- memory pressure on this machine (§11);
- a visual check that flags levels (D11);
- VisA defects cut off by the centre crop (D20). This would stop the pilot after the OSF registration, and the plan change would need a registered update (§13);
- a VisA mask encoding that cannot be interpreted safely, which stops step 6a (R3);
- the supervisor's written confirmation (D16) not obtained, or the OSF registration (D19) not made, which keeps Stage 6 closed.

## 17. Staged execution sequence

Each stage ends with a report and waits for explicit approval. "Benchmark data" means any VisA, MVTec AD or M2AD image or mask (D21).

| Stage | Content | Benchmark data | Outcome seen | Gate before it |
|---|---|---|---|---|
| 2 (this draft) | audit and plan, revisions 1–7 | none | none | — |
| 3. Implementation and fake-data tests | pilot code following §3–§11: opt-in raw-feature statistics (default PatchCore path and gate config hash unchanged, asserted by a test); group builder (D10 sizes and sources asserted); shifted loader with the D18 order and the R1 units; mask-only crop-check tool with the raw mode and value-set inspection and the opt-in nearest-neighbour pilot mask pipeline (D20, R3, R4, with the V1 formula), tested without any VisA file on synthetic masks in {0, 1} and {0, 255}, a documented multiclass mapping, and unsupported encodings that must STOP; visual-preflight renderer that writes the attribution and modification record (D11, R8); runner with run log, resource sampler, disk gate (R6), a Git manifest of outside-Git files with SHA-256 and location (D22, R5), and the Git table of drift sufficient statistics (V2); analysis (D3, D4 with pairing, D8 SCR with the R7 replicate rule, D9 criteria, D15 statuses); a guard that makes the pilot runner refuse MVTec AD and M2AD (D2); the D13 CI change in its own commit. All tests use tiny fake images and random weights; all existing tests pass | none | none | **GO after the plan-only commit**: this file alone committed, with the user's explicit authorization, before any code |
| 4. Synthetic-only software and resource checks | end-to-end run of the Stage 3 code on synthetic images generated in memory, with real tensor shapes, the real group sizes from `datasets.toml` (no VisA file, CSV or metadata opened, R2) and random weights; peak working set, peak committed memory, time per forward pass, projected output sizes; capsules decision (D1) taken from it and recorded | none | none (synthetic scores are meaningless and discarded) | **GO after Stage 3**: code, fake-data tests and report complete. Subject to the stage's own synthetic software and resource checks. It needs **no** supervisor confirmation and **no** OSF registration, because it uses no benchmark image, mask, CSV or annotation (D21, R2) |
| 5. Written supervisor confirmation and OSF registration | the supervisor's dated written confirmation of S1–S5 and the delegation S6 (D16), quoted in a dated decision log; freeze: final plan and analysis code committed, SHA-256 recorded; OSF registration by the user (D19), its date and identifier quoted; optional email to the supervisor | none | none | **PENDING**: written supervisor confirmation (D16) and OSF registration (D19). Before them: Stage 4 reported and the capsules decision recorded (D1) |
| 6. First real-data access, preflight, then the authorized pilot | in this order, each step reported before the next: **6a** read the split CSV rows of the pilot objects to locate their masks (R2); inspect every mask's raw mode and value set, and STOP if the encoding cannot be interpreted safely (R3); mask-only crop check comparing each mask immediately before and after the crop, with masks emptied by resizing reported separately (D20, R4); STOP if crop_loss_percent (V1) is strictly more than 5 % for any object; **6b** dataset file check (`verify_datasets.py`), greyscale check per object, manifests from the split CSV and leakage checks; **6c** visual preflight (contact sheets, objective contrast ratio), then STOP until the delegated reviewer has inspected the evidence (D11); only the minimum evidence is shared, with attribution, licence reference and modifications (R8, §7.4); **6d** resource gate for the next object (D12 memory, R6 disk); **6e** authorized pilot run, one object at a time, 5 seeds, all conditions; large outputs under `outputs/milestone3/`, compact tables and the manifest of outside-Git files under `results/milestone3/` (D17, D22, R5, V2) | yes | 6a–6d: none; 6e: yes | **NO-GO until Stage 5 is complete**: the D16 written confirmation and the D19 OSF registration both exist and are cited. Then every real-data preflight gate (6a–6c) and resource gate (6d) must pass, with explicit authorization for each step 6a–6e |
| 7 | independent recomputation, analysis, `docs/MILESTONE3_PILOT_REPORT.md`, `VERIFICATION.md` rows; local commit only | results only | yes | Stage 6 reported |

- A STOP in 6a or 6c, or any other change to the registered plan, is followed by a dated plan revision and a dated OSF update, both before 6e (§13).
- If capsules passed the Stage 4 check but fails the 6d gate on the day, it is reported as **BLOCKED — resource constraints**. It is never dropped silently.

Real lighting: **BLOCKED** (§12, C5). It is not a stage of this plan.

Never touched: `results/reproduction/`, `results/diagnostics/`, `results/pilot/` and the other v1 results, the frozen configs and their locks, the authors' reference clone.

## 18. Decisions

Each entry gives the decision as relayed by the user, how this plan applies it, and the justification from the revision 2 recommendation that was reviewed.
- Revision 3: D13, D16, D17 and D19 were decided.
- Revision 4: all other decisions were decided. Where a ruling changed the recommendation, the superseded recommendation is stated in one line.
- Revision 5: the implementation points R1–R8 were decided (§18.1). The entries below are updated where a ruling refines them.
- Every decision is ChatGPT's, under the delegation S6 as reported by the user. **No entry is confirmed by the supervisor in writing**, and none may be presented as the supervisor's approval.

### D1. Pilot dataset and categories

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** VisA development pilot using cashew, chewinggum, fryum and pipe_fryum. Capsules only after a resource check completed before observing outcomes.

**Application.**
- Core objects, fixed: **cashew, chewinggum, fryum, pipe_fryum**, the VisA objects with at most 453 training normals ([datasets.toml](../configs/datasets.toml)).
- **capsules** (542 training normals) is added only if the Stage 4 synthetic memory test shows that it passes the D12 rule against the memory available on this machine. No benchmark image and no outcome exists at that point.
- The decision is recorded in the frozen plan before the OSF registration (Stage 5). If capsules passes in Stage 4 but fails the Stage 6d gate, it is reported BLOCKED (§17).

**Why (revision 2).**
- [chunk03.md:21](chunk03.md): thresholds may be adjusted after the pilot only if the pilot categories are kept out of the final analysis. VisA is not a final dataset ([PROTOCOL.md:68](PROTOCOL.md)), so the confirmatory QR1/QR2 test can later use all 15 MVTec categories and M2AD, with thresholds frozen on VisA.
- VisA's stated role is development ([datasets.toml](../configs/datasets.toml) `role`; P7).
- It was verified earlier, with masks: FULL_PASS, 0 missing files (`results/datasets/visa_check.json`). `verify_datasets.py` checks the `image` and `mask` path of each CSV row (l. 142-144).
- 50 test normals per object instead of 23–41 on MVTec: less BA noise (§7.2).
- No P21 conflict (D2).
- The list is chosen on training-set size, which is a cost, not an outcome. That introduces no selection bias on results.

**Rejected.** A (MVTec screw, pill, capsule): literal P21 conflict, fewer test normals, and the three would have to be dropped from the confirmatory QR1/QR2 test. C: same problems. The fallback A′ of revision 2 is not used.

**Limits, stated in advance.**
- The four core objects are single food items: the result says nothing yet about PCBs or multi-instance scenes.
- No greyscale object, so the 4-point case of §3.2 is not exercised (it is covered by unit tests).
- VisA images are not square (D20).

### D2. P21 and an MVTec AD pilot

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** VisA pilot; document the P21 wording discrepancy for future clarification. Do not bypass frozen MVTec selection rules.

**Application.**
- No MVTec AD or M2AD image is read or evaluated in Milestone 3.
- `config.require_frozen_selection` and `require_m2ad_unblocked` are neither modified nor bypassed. The pilot runner refuses any dataset other than VisA, with a Stage 3 test.
- The discrepancy is recorded as C2 (§19): PROTOCOL.md P21 says "before any M2AD run", while `config.require_frozen_selection` and the comment in `protocol_v2.2.toml` [selection] say "M2AD or MVTec AD evaluation" ([config.py:134-135](../src/lightshift/config.py)).

**Why (revision 2).** It avoids weakening a safety check in mid-project. An exemption for diagnostics would be a precedent that later code could abuse.

### D3. ρ aggregation over seeds

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Average across seeds first, then calculate Spearman.

**Application.**
- Per (object, condition): take the mean over the 5 seeds of the drift (per layer) and of the AUROC drop.
- Then ρ over the 5 families within (object, severity).
- Then the mean of ρ over objects and severities, per layer: the QR1 statistic.
- Report the same statistic computed seed by seed, as a spread only.

**Why (revision 2).** The question is about the detector in expectation over splits and coresets. Averaging first removes seed noise from both variables, and seed noise biases ρ towards 0. A ρ per seed, then averaged, would mix that bias in.

### D4. Bootstrap unit for ρ

**Decision: APPROVED WITH CONDITIONS — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Image-level resampling of test and target-pool images; preserve pairing across conditions; never treat spatial positions as independent inferential samples.

**Application** (option ρ-1 of §10, with 10,000 resamples, [protocol_v2.2.toml:93](../configs/protocol_v2.2.toml)):
- Per object, resample test images. Each drawn image comes with its reference version and all its shifted versions, and the same draw serves all 5 seeds, since the test is the same.
- Independently, per seed, resample that seed's target-pool images, each with all its conditions.
- Drifts are recomputed from per-image channel sums, so the positions of an image are never resampled on their own.
- Recompute the AUROC drops, drifts and ρ. Overall: objects first, then images inside each.
- The bootstrap RNG seed (0) is recorded.

**Conditions status.** Written into §10. They are met only once implemented and covered by Stage 3 fake-data tests: the same image IDs in every condition and seed of one resample, and the image as the resampling unit.

**Why (revision 2).** It is the protocol's own unit for per-category intervals ([PROTOCOL.md:118-123](PROTOCOL.md)), applied to ρ. Seeds are not a population (ρ-3); 4–5 objects alone give an uninformative interval (ρ-2).

**Stated limits.**
- The interval covers image sampling only: not the choice of shift families, and not the bank (refitting coresets per resample is infeasible). Bank variability appears in the seed spread.
- With 4–5 objects, the object stage is weak.

### D5. Source of μt

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Target statistics from shifted target-pool normals, without labels or test leakage.

**Application.** The shifted target pool: 80 training normals per seed ([PROTOCOL.md:105](PROTOCOL.md), "as MVTec AD" for VisA). No label and no test image is read for μt. The reference-condition drift is reported as the noise floor. Under D21 these statistics are real-data work (Stage 6e).

**Why (revision 2).** It needs no label and is disjoint from the test. It isolates the lighting effect on normal appearance. It avoids the "statistics from the test batch" leak ([chunk06.md:27](chunk06.md)). It matches the data the next milestone's B2a will use (target normals). 80 × 784 positions give precise means.

**Rejected:** test images (defects mixed in, test used); test normals (needs labels).

### D6. Drift features

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Raw layer2/layer3 feature maps; spatial positions are descriptive observations only.

**Application.**
- Raw `FeatureExtractor` outputs for layer2 (512 channels) and layer3 (1024 channels), accumulated per image as float64 sums and sums of squares over its positions.
- σs is the population standard deviation over all bank positions. The positions describe the distribution. They are never an inferential sample size (D4).
- Report the channels dropped by `channel_drift` (σs ≤ 1e-6).
- Supplementary, with no criterion: the same index in PatchCore's 1024-d embedding space.
- Requires: an opt-in accessor, with the default path and the gate config hash unchanged (a test asserts both).

**Why (revision 2).** "Per layer" and "per channel" ([chunk03.md:30](chunk03.md)) only make sense on backbone channels, and the embedding mixes the layers (§3.3). Unfold padding would bias the means.

### D7. Outcomes and AU-PRO

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Image AUROC primary, AU-PRO at 0.30 secondary with a separate conclusion; no AU-PRO for perspective.

**Application.**
- QR1 **primary** outcome: image AUROC drop.
- QR1 **secondary** outcome: AU-PRO at FPR 0.30 drop, analysed the same way. It gets its own conclusion against the same criterion and is never merged into the primary verdict (§15).
- Supplementary: AU-PRO at 0.05 and pixel AUROC.
- AU-PRO and pixel metrics are **NOT RUN for perspective**, which moves pixels; perspective is outside the 5 families anyway. Blur keeps pixel positions and stays valid.
- Requires: extend `test_photometric_shifts_do_not_move_pixels` to contrast, shade and blur (§3.5).

**Why (revision 2).** The hypothesis names both ([chunk03.md:110](chunk03.md)), but P10 ranks AU-PRO as complementary ([PROTOCOL.md:47](PROTOCOL.md)). One primary outcome avoids two chances at a PASS.

### D8. QR2 signed contribution ratio

**Decision: AMENDED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Calculate the ratio only when mean balanced-accuracy loss is at least 0.05. Call it a signed contribution ratio, not an ordinary percentage share. Report numerator and denominator separately, do not clip, and explain negative or above-100% values.

**Application** (§4.1):
- Per (object, condition): take the seed means of the ranking, calibration and BA losses.
- For a family f, take the cells of all 3 levels × all objects. SCR_f = Σ calibration loss / Σ BA loss over those cells.
- SCR_f is computed only if the mean BA loss over those cells is ≥ 0.05; otherwise it is "undefined" and the QR2 criterion is not evaluable for f. Per-cell SCRs follow the same rule.
- Numerator, denominator and Σ ranking loss are reported next to every SCR. SCR is written as a ratio, not a percentage. No clipping.
- Negative and above-1 values, explained in advance:
  - SCR itself cannot be negative under the 0.05 condition, because calibration loss is never negative and the denominator is then positive.
  - SCR > 1 means Σ ranking loss < 0. The shifted sets are easier to rank than the reference, and the threshold loses more than the whole BA loss.
  - In that case the ranking contribution, 1 − SCR, is negative.
- Interval: the image-level bootstrap of D4 applied to SCR_f, with the R7 rule:
  - eligibility tested in every replicate;
  - valid and invalid counts reported;
  - interval from valid replicates only, labelled "conditional" if any were excluded;
  - undefined values never set to zero, and no clipping.

**Superseded recommendation (revision 2).** "Pooled share", with no rule on naming, on separate reporting or on explaining values outside [0, 1].

**Why the 0.05 condition and the pooling (revision 2).** One false alarm moves BA by 1.0 point on VisA (§4.1). Below 5 points the ratio is driven by a handful of images. A ratio of sums is stable where a mean of ratios is not.

### D9. Numeric criteria

**Decision: APPROVED WITH CONDITIONS — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Use rho >= 0.5 per layer and signed contribution ratio >= 0.50 for brightness and gamma as exploratory operational criteria, not statistical proof.

**Application.**
- **QR1:** mean ρ ≥ 0.5, with one verdict **per layer** (two verdicts) and no "at least one layer" rule.
- **QR2:** SCR_brightness ≥ 0.50 **and** SCR_gamma ≥ 0.50, judged on the point estimates.
- The 95 % intervals are reported, and when an interval contains the threshold, the report says so.
- Sign convention: AUROC drop = reference − shifted, so ρ > 0 supports QR1.
- Conditions: every verdict is labelled "exploratory operational criterion", and no verdict is presented as a statistical test or as proof (§15). The report template repeats this wording.

**Why (revision 2).**
- They are the only numbers in the specification, and they were written before any result ([chunk03.md:110-111](chunk03.md)).
- They are not trivially met. With 5 points the null standard deviation of one ρ is 0.5, so a mean of 12–15 cells reaching 0.5 under the null is unlikely even with strong dependence between cells. This is an argument, not a test, which is why the criteria are exploratory.
- The confirmatory versions are frozen only after the pilot ([chunk03.md:21](chunk03.md); §13).

### D10. Milestone 3 groups

**Decision: APPROVED WITH CONDITION — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Clarify existing data groups without changing membership or provenance.

**Application.** The clarification of §7.1 lives in this plan, and no v2.3 is made now. The text-vs-table inconsistency ("source_calibration optional") goes into the v2.3 list (C3). Condition status: met by the §7.1 wording. The Stage 3 tests check the implementation against it (group sizes, source folders, disjointness).

**Why (revision 2).** Milestone 3 changes no frozen value, and a protocol version for a wording issue would add risk with no benefit now. The protocol table already defines the groups for VisA "as MVTec AD" ([PROTOCOL.md:107](PROTOCOL.md)).

### D11. Visual check at level 3

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Retain flagged severity levels and report the predeclared sensitivity analysis. Do not claim the visual check is complete until the delegated reviewer has inspected the actual evidence.

**Application.**
- When: Stage 6c, after the OSF registration (D21: the check reads images).
- Evidence: level 3 of the 5 families, plus blur and perspective, for a fixed sample. Per object, the sample is the 10 defective test images at positions 1, 11, 21, … of the split CSV order, with the mask outline.
- Objective supplement: the ratio of defect-to-surrounding grey-level contrast after vs before the shift, from the masks.
- Judgement: human or reviewer judgement, never Claude's. A level is **flagged** if the defect is invisible in ≥ 5 of the 10 images.
- **The check is NOT DONE.** It is recorded as complete only after the delegated reviewer has inspected the actual evidence. The plan then quotes the reviewer's flags, dated.
- Flagged levels **stay in the pilot**. Results are also reported without them, as a pre-declared sensitivity analysis. The flags feed the v2.3 proposal for the main study (C4).
- Sharing (**R8, APPROVED WITH CONDITIONS**): only the minimum evidence needed for review, with the attribution, the licence reference and the list of modifications (§7.4). The dataset is never shared in bulk.

**Why (revision 2).**
- Removing a level would change the frozen v2.2 ([PROTOCOL.md:141](PROTOCOL.md)).
- Keeping it with a pre-declared sensitivity analysis is outcome-independent. Under the new stage order the flags are set after the registration but before any score exists.
- Human judgement is what chunk06 asks for ([chunk06.md:99](chunk06.md)).

### D12. Resource gate

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Synthetic memory test; require available commit memory >= 1.25 times measured peak commit usage. Otherwise BLOCKED.

**Application** (§11):
1. Stage 4: synthetic memory test on capsules-sized, then chewinggum-sized groups (synthetic images, random weights, real tensor shapes and group sizes, no benchmark data). It measures the peak working set, the peak committed memory and the time per forward pass. It decides capsules (D1).
2. Before each object's real run (Stage 6d): commit available ≥ 1.25 × the measured peak committed. The pagefile's potential maximum is not counted.
3. Otherwise: **BLOCKED — resource constraints**. Closing other programs and checking again is allowed. Changing seeds, images, families, batch size or any computation is not.
4. Optional and allowed: the memory-lean bank build of §11, if a test proves bit-identical features and coreset indices.
5. Disk gate (**R6, APPROVED**): before each real run, the available space on the output volume must be at least the projected outputs + 5 GB. Otherwise **BLOCKED — resource constraints**.

**Superseded recommendation (revision 2).** A random-weights run on the real images. Under D21 that would have been real-data work.

**Why 1.25 (revision 2).** It is an engineering margin, not a statistic. In the gate, committed memory exceeded the working set by 33 % under pressure. A 25 % margin over a *measured* committed peak covers allocator variation for fixed image sizes.

**Estimated need:** ≈ 5.3 GB of commit available for a core object and ≈ 6.6 GB for capsules (1.25 × the §11 estimates), against 2.80 GB in the 30 December snapshot.

### D13. CI legacy step

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing. Not implemented.

**Decision text.** Separate legacy v1 reporting from mandatory CI, and keep standard CI non-mutating. Do not merely add `git diff --exit-code -- results/` after scripts that regenerate tracked outputs. Prefer isolated temporary output directories or a separate, explicit legacy-reporting workflow.

**Consequence for this plan.** It replaces the revision 2 recommendation (in-place run plus `git diff`). The implementation outline is in §14:
- `verify.yml` is reduced to install and unittest;
- a separate workflow runs the six scripts with outputs in a temporary directory and compares the CSVs;
- three scripts need a location parameter, with the default unchanged.

It is done in Stage 3, in its own commit. Whether a mismatch found by the legacy comparison should fail that workflow or only be reported is left to the Stage 3 review. A mismatch is recorded as a reproducibility finding, and the committed CSVs are never regenerated to make it pass.

### D14. Seeds

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** One seed controls both split and coreset selection.

**Application.** One seed s ∈ {0, …, 4} drives both `split_scenes(…, seed=s)` and `fix_seeds(s)` before the coreset. The bootstrap uses its own `default_rng(0)`.

**Why (revision 2).** It is the gate's convention. P14 asks for ≥ 5 seeds for split and coreset and does not require them to be crossed; crossing them (25 runs) brings nothing to a pilot.

### D15. Status rules

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Milestone 3 is PARTIAL at best while real-lighting evaluation is blocked.

**Application** (§15):
- Execution: PASS, FAIL or PARTIAL.
- Hypotheses: PASS = criterion met; FAIL = not met, which means "hypothesis not supported", not a milestone failure; PARTIAL = evaluable in only part of the cells, with the count. All verdicts are exploratory (D9).
- Real-lighting checkpoint: BLOCKED.
- Milestone 3 overall: PARTIAL at best.
- Synthetic degradation is descriptive. Per (family, level), the report flags an AUROC drop ≥ 3 points. It also flags an FPR at the source threshold ≥ 2 × the reference FPR at the same threshold, computed only when the reference FPR > 0. Neither flag is a pass mark.

### D16. Decision record

**Decision: APPROVED WITH CONDITION — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Obtain a dated written confirmation from the supervisor before any real-data experiment. The record must confirm the reported delegation to ChatGPT and the S1–S5 decisions. Do not claim that the supervisor personally approved individual decisions unless written evidence exists.

**Condition status: NOT MET.** No written confirmation exists in the repository or has been shown.

**Consequences.**
- Under D21, "any real-data experiment" includes every access to a benchmark image or mask. The confirmation is therefore obtained in Stage 5, before Stage 6.
- Until the confirmation exists, S1–S6 stay "reported by the user, not documented" (§0).
- When it exists, its date and sender (redacted as needed) and the exact decisions it names are quoted in a dated decision log in the repository. Only those decisions may be marked "CONFIRMED — supervisor (written)" (provenance legend).
- Decisions taken by ChatGPT stay "APPROVED — delegated reviewer" or "AMENDED — delegated reviewer" even after the confirmation. A confirmation of the delegation is not a supervisor approval of each decision.

**Why.** The teacher checks every claim. MILESTONE2_HANDOVER.md:9 still says Milestone 3 will not start before the teacher's review.

### D17. Large outputs

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Keep large outputs, feature banks, caches and raw experimental artifacts outside Git. Track code, configurations, manifests, hashes and concise results summaries in Git.

**Application, with D22.**
- Outside Git, under `outputs/milestone3/` (already excluded by `.gitignore`): patch-score grids and AU-PRO maps, per-image channel sums, feature banks, any cache, synthetic-test outputs and other bulky intermediates.
- In Git, under `results/milestone3/`:
  - manifests (image IDs per group and seed);
  - run records (commit, config hash, seeds, versions, hardware, resources);
  - a manifest of every file kept outside Git, with its SHA-256 and relative location (R5);
  - per-condition metric tables;
  - the per-image scalar score tables and the drift sufficient statistics (D22, R5, V2).
- Committed records contain no Windows user path (repository rule). Locations are relative to the repository or to `%USERPROFILE%`.

**Estimate:** ≈ 0.2 GB per object outside Git (§11).

### D18. Transformation order and blur scale

**Decision: AMENDED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Define blur radius in canonical model-input pixels after agreed resize/crop preprocessing; document transformation order.

**Application** (§5):
- The order is: load → RGB → Resize(256) on the short side → CenterCrop(224) → shift → ToTensor → Normalize. Masks: the pilot mask pipeline of §5 (encoding-aware binarization, nearest-neighbour Resize(256), CenterCrop(224)), unshifted.
- **R1, APPROVED WITH REFINEMENT:** every family is applied at that point.
  - The spatial parameters are in 224-pixel units: the blur radius (1, 2, 3 px, `ImageFilter.GaussianBlur`, [shifts.py:77-78](../src/lightshift/shifts.py)) and the perspective displacement (§5).
  - Brightness, contrast, gamma, temperature and shade keep their own units.
  - The ruling's "noise" has no family in v2.2.
- Each output row logs the order version and `shifts.describe(family, level)`.

**Superseded recommendation (revision 2).** Shift the original full-resolution image first (the v1 order, `experiments/build_features.py:42`), and only log the effective blur radius.

**Why it matters.** On a large original image, a radius of 3 px applied before resizing becomes under 1 px at the model input, so the blur levels would be weaker than their names. The protocol does not fix the pixel grid or the order (PROTOCOL.md §5), so the amendment changes no frozen value. It is listed for v2.3 (C6).

### D19. Independent timestamp and AI-use record

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Use an OSF registration or deposit as the independent timestamp before the relevant real-data experiments. An email to the supervisor may provide additional documentation. Do not claim that registration has already occurred.

**Status of the registration: NOT DONE.**

**Application.**
- "Relevant real-data experiments" are set by D21: the first access to any benchmark image or mask. The registration is made in Stage 5, before Stage 6.
- The user registers on OSF the frozen plan, its SHA-256 and the analysis-code commit. No dataset file, image or feature goes to OSF: the dataset licences apply.
- The OSF registration date and identifier are then quoted in the repository. Later plan changes before outcomes are dated OSF updates (§13).
- The AI-use log records that the decisions were proposed by Claude and taken by ChatGPT under the reported delegation.

**Why.** [chunk06.md:76](chunk06.md); AI review gives no independent date (§13).

### D20. VisA crop

**Decision: APPROVED WITH CONDITIONS — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Mask-only crop check first. A defect is completely cropped if a previously nonempty mask becomes empty after cropping. Report per-object counts and percentages; STOP if more than 5% are lost.

**Application.**
- Step 6a, the first real-data operation of Stage 6. It reads only the split CSV rows of the pilot objects, to locate the masks (R2), and the mask files: no image and no model.
- **Encoding first (R3, AMENDED — delegated reviewer).** For every mask file of the pilot objects, record the raw PIL mode and the set of values. Masks are not assumed to be 0/255.
  - Supported: {0, 1} and {0, 255}, binarized as value > 0 = defect.
  - A multiclass mask is handled only through an official, documented VisA mapping, cited in the record.
  - Any other mode or value set, or a multiclass mask with no documented mapping: **STOP**, because the encoding cannot be interpreted safely.
  - Stage 3 adds synthetic tests for each supported encoding and for the STOP cases, without accessing VisA.
- **Transform** (pilot mask pipeline, §5): binary mask → Resize(256) on the short side with **nearest-neighbour** interpolation → CenterCrop(224). The same pipeline gives the masks for AU-PRO and pixel AUROC. The Milestone 2 bilinear transform and its "value == 1" rule are not used in the pilot (C7).
- **Crop loss (R4, APPROVED WITH REFINEMENT).** Each mask is compared **immediately before and after the crop**, i.e. after the nearest-neighbour Resize(256) and after CenterCrop(224). A crop-induced complete loss is a mask that is nonempty before the crop and empty after it.
- **Reported separately, with no stop rule:** masks that were nonempty at original resolution and became empty during resizing. They are not in the crop-loss numerator (V1). Also reported, descriptively: the fraction of mask area kept by the crop.
- Per object: counts and percentages of defective test images, masks emptied by resizing, and crop-induced complete losses.
- **Crop-loss percentage (V1, APPROVED — delegated reviewer)**, per object: crop_loss_percent = masks_emptied_by_crop / masks_nonempty_before_crop × 100. The percentage relative to all originally defective images of the object is reported separately.
- **STOP** if crop_loss_percent is strictly more than 5 % for any object. The alternative, for example a square resize, changes the validated pipeline and needs a decision and a registered plan update.
- Conditions status: **NOT DONE**. They are met only when the check has run and its per-object table is reported.

**Why (revision 2).** Defects outside the crop cap the AUROC and add noise unrelated to lighting. The check uses geometry, not outcomes.

### D21. Scope of real-data work

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Any access to or processing of actual benchmark images or masks counts as real-data work, including visual checks, crop checks, target statistics and scoring. Written supervisor confirmation and OSF registration must both precede the first such operation.

**Application.**
- Real-data work moves to Stage 6. That covers reading the split CSVs, `verify_datasets.py`, the greyscale check, the image-size measurement, the crop check, the visual check, the target statistics and the scoring.
- Stages 3 and 4 use fake or synthetic data only.
- Stage 5 obtains the confirmation and makes the registration.
- **R2, APPROVED:** reading VisA split CSVs, file names, labels or annotation metadata is also real-data access. The Stage 4 test uses only the counts already recorded in `configs/datasets.toml`. They were taken from the VisA CSV in an earlier milestone, and reading that repository file is not an access to VisA.
- Already existing: `results/datasets/visa_check.json` (FULL_PASS) comes from an earlier milestone. It is not redone, and it does not count as a Milestone 3 operation.

**Superseded recommendation (revision 3).** The written confirmation before Stage 4 and OSF before Stage 6, with dataset reads in Stage 4. A consequence of the new order: the preflight checks now come after the registration, so a preflight STOP needs a dated OSF update (§13).

### D22. Per-image score tables

**Decision: APPROVED — delegated reviewer** (relayed by the user, 30 December 2026). Not confirmed by the supervisor in writing.

**Decision text.** Compact per-image score tables required to reproduce metrics remain in Git. Large feature banks, caches and bulky intermediate outputs stay outside Git, with hashes and locations recorded.

**Application.**
- In Git (**R5, APPROVED WITH CONDITION**): per-image scalar score tables (§18.1, R5), and the drift sufficient statistics of V2 (**APPROVED WITH REFINEMENT**, §18.2). This follows the Milestone 2 precedent of per-image `scores.csv` ([MILESTONE2_FINAL_REPORT.md:101](MILESTONE2_FINAL_REPORT.md)).
- Outside Git: per-image channel sums, AU-PRO maps and the patch-score grids behind them, feature banks and other bulky intermediates. Condition: each one is listed in a manifest in Git, with its SHA-256 and location. No per-image feature vector, feature bank or bulky intermediate tensor is stored in Git (V2).
- Superseded recommendation (revision 3): per-image score tables outside Git. C10 is resolved.

### 18.1 Implementation points R1–R8: proposals (revision 4) and rulings (revision 5)

Claude proposed these points in revision 4. The delegated reviewer (ChatGPT) ruled on them, relayed by the user on 30 December 2026. **The rulings are not confirmed by the supervisor in writing.**

| # | From | Point | Proposal (revision 4) | Ruling (revision 5), as relayed | Status |
|---|---|---|---|---|---|
| R1 | D18 | Does the canonical-pixel rule apply to blur only, or to every family? | every family after CenterCrop(224) | Apply shift operators after deterministic resize/crop to the canonical 224 × 224 model input. The 224-pixel unit applies to spatial parameters (blur radius and geometric displacement). Brightness, gamma and noise retain their own units. | **APPROVED WITH REFINEMENT — delegated reviewer**. Applied in §5 and D18. v2.2 has no noise family |
| R2 | D21 | Is reading the VisA split CSV real-data access? | yes (conservative); manifests built in Stage 6 | Reading VisA split CSVs, filenames, labels or annotation metadata counts as real-data access. It must occur only after written supervisor confirmation and OSF registration. | **APPROVED — delegated reviewer**. Applied in §7.3, §17 (6a, 6b) and D21 |
| R3 | D20 | The evaluation binarization assumes masks stored as 0/255 | record the mask value set; STOP if it is not {0, 255} | Do not assume masks are exclusively 0/255. Inspect raw mask mode and values. Support {0,1} and {0,255}; handle documented multiclass masks through the official mapping. Stop if the encoding cannot be interpreted safely. Add synthetic tests for supported encodings without accessing VisA. | **AMENDED — delegated reviewer**. Applied in §5, D20, Stage 3 tests and step 6a. Inspection: **NOT DONE** |
| R4 | D20 | "Previously nonempty": before or after the resize? | compare after the resize with after the crop; report masks emptied by the resize, with no stop rule | Compare masks immediately before and after cropping to calculate crop loss. Report masks emptied during resizing separately. The 5% stopping threshold applies to crop-induced complete defect loss. Use nearest-neighbour mask interpolation. | **APPROVED WITH REFINEMENT — delegated reviewer**. Applied in §5 and D20. Denominator: V1 (APPROVED, revision 6) |
| R5 | D22 | Which tables are "compact"? | in Git: per-image image scores and per-channel means; outside Git: patch-score grids and per-image channel sums | Keep per-image scalar score tables and aggregated per-channel means in Git. Keep per-image channel sums, AU-PRO maps, feature banks and bulky intermediates outside Git, with hashes and locations recorded in a manifest. | **APPROVED WITH CONDITION — delegated reviewer**. Condition: the manifest of outside-Git files; to be implemented in Stage 3. Drift statistics: V2 (APPROVED WITH REFINEMENT, revision 6) |
| R6 | D12 | Disk condition not named in the D12 ruling | keep C: free ≥ projected outputs + 5 GB | Retain the disk gate: available space on the output volume must be at least projected outputs plus 5 GB. | **APPROVED — delegated reviewer**. Applied in §11 and D12 |
| R7 | D8 | Bootstrap replicates where the SCR is undefined | count them; interval from the defined replicates, labelled "conditional" | Apply the SCR eligibility threshold to every bootstrap replicate. Report valid and invalid replicate counts. Compute the interval only from valid replicates and label it conditional if any replicates are excluded. Never replace undefined values with zero or clip the ratio. | **APPROVED WITH CONDITION — delegated reviewer**. Applied in §4.1 and D8 |
| R8 | D11 | Sending visual evidence off this machine; VisA licence | the user sends it after checking the licence text | The original Amazon Science repository and AWS Open Data Registry identify VisA as CC BY 4.0. Record attribution, license reference and modifications. Record the conflicting third-party Anomalib license description as a metadata discrepancy. Share only the minimum evidence needed for review, not the dataset in bulk. | **APPROVED WITH CONDITIONS — delegated reviewer**. Applied in §7.4, D11 and C11. The licence sources were identified by the reviewer; Claude has not read them |

### 18.2 Readings V1 and V2: proposals (revision 5) and rulings (revision 6)

Claude proposed these readings in revision 5. The delegated reviewer (ChatGPT) ruled on them, relayed by the user on 30 December 2026. **The rulings are not confirmed by the supervisor in writing.**

| # | From | Point | Proposal (revision 5) | Ruling (revision 6), as relayed | Status |
|---|---|---|---|---|---|
| V1 | R4, D20 | Denominator of the crop-loss percentage used by the 5 % STOP rule | the masks nonempty immediately before the crop; the percentage over all defective test images also reported | The crop-loss denominator is the number of masks nonempty immediately before cropping. crop_loss_percent = masks_emptied_by_crop / masks_nonempty_before_crop × 100. Report the percentage relative to all originally defective images separately. The STOP threshold remains strictly more than 5% crop-induced complete mask loss per object. Resize-induced mask loss is reported separately and is not included in the crop-loss numerator. | **APPROVED — delegated reviewer**. Applied in D20, §17 (6a) and C7 |
| V2 | R5 | The R5 ruling names "aggregated per-channel means", but the drift index also divides by σs | keep μs, σs and μt per (object, seed, layer) in Git | Keep compact sufficient statistics in Git for independent reconstruction of reported drift calculations. At minimum, retain μs, σs and μt at the granularity required by the computation: object, seed, layer, channel and relevant shift condition. Also retain any additional sufficient statistics required by the final drift equation. Do not store per-image feature vectors, large feature banks or bulky intermediate tensors in Git. | **APPROVED WITH REFINEMENT — delegated reviewer**. Applied in §3.4, D17 and D22 |

How V2 is applied:
- **Drift equation** (`metrics.channel_drift`): drift = mean over the kept channels of |μt − μs| / σs, where a channel is kept if σs > 1e-6.
- **Sufficient statistics:** μs, σs and μt, plus the fixed 1e-6 constant, which is recorded in the run record. No other sufficient statistic is needed for the point estimate.
- **Granularity:**
  - μs and σs: per object, seed, layer and channel.
  - μt: per object, seed, layer, channel and condition. The reference condition is included, so the noise floor can be reconstructed.
- **Layers:** layer2 (512 channels) and layer3 (1024 channels), plus the 1024 channels of the supplementary embedding-space drift (D6), since that drift is also reported.
- **Size:** 2,560 channels × 24 vectors (22 μt, μs, σs) × 5 seeds × 8 B ≈ 2.5 MB per object in float64 (estimate).
- **Also stored as metadata:** the number of images and of positions behind each μ and σ. They are not needed for the equation, but they let a reader check the aggregation.
- **Not in Git:** the per-image channel sums used by the image-level bootstrap (D4). The drift intervals therefore still need the outside-Git files listed in the manifest (R5).

Notes, not open:
- The pilot mask pipeline (R3, R4) differs from the Milestone 2 gate's mask transform. The gate path is unchanged, so the pilot's pixel metrics are not computed with the gate's mask rule (§5, C7).
- R1 names noise, which is not a family of protocol v2.2. Nothing is added.

## 19. Protocol conflicts and amendments

**Amendments to the frozen protocol v2.2 required for Milestone 3: none.** No frozen value is changed. The pilot rules live in this plan, frozen and registered at Stage 5.

| # | Conflict | Where | Handling in Milestone 3 | For v2.3 (later, needs review) |
|---|---|---|---|---|
| C1 | The protocol has no QR1/QR2 rules | §2 | rules in this plan (D3–D9) | add the confirmatory QR1–QR6 hypotheses after the pilot (preregistration) |
| C2 | P21 wording: "M2AD" in PROTOCOL.md vs "M2AD or MVTec AD" in code and config comment | [config.py:134-135](../src/lightshift/config.py) | not triggered: VisA pilot (D2, APPROVED). The frozen selection rules are not bypassed; the pilot runner refuses MVTec AD and M2AD | align the wording (documented for future clarification, D2) |
| C3 | `source_calibration` called optional in §4 text, required in the table and for the source threshold | [PROTOCOL.md:101-107](PROTOCOL.md) | required in this plan (D10, APPROVED WITH CONDITION: membership and provenance unchanged) | fix the text |
| C4 | Visual check "before the protocol is frozen" never done | [PROTOCOL.md:141](PROTOCOL.md) | D11 (APPROVED): Stage 6c, after the OSF registration (D21); levels retained, pre-declared sensitivity analysis; **NOT DONE**, and not complete until the reviewer has inspected the evidence | remove the flagged levels for the main study, if any |
| C5 | chunk08 puts real lighting in the week-5 pilot; M11 blocks M2AD until the VisA selection | [chunk08.md:108](chunk08.md); [PROTOCOL.md:169](PROTOCOL.md) | real-lighting part BLOCKED; Milestone 3 PARTIAL at best (D15) | decide which real-lighting data are used and when (M2AD after selection, or MVTec AD 2 public part) |
| C6 | The protocol fixes neither the pixel grid of the shift parameters nor the order of shift and resize; v1 shifted the original image | PROTOCOL.md §5; [build_features.py:42](../experiments/build_features.py); D18 | D18 (AMENDED) and R1 (APPROVED WITH REFINEMENT): every family after the crop; spatial parameters (blur radius, perspective displacement) in 224-pixel units; other parameters in their own units; order in §5 | state the pixel grid and the order in the protocol |
| C7 | VisA preprocessing not specified | D20 | Milestone 2 image transform; pilot mask pipeline with the encoding inspection (R3, AMENDED) and nearest-neighbour resizing (R4); crop check first (6a), STOP if crop_loss_percent (V1) is strictly more than 5 %; the gate's bilinear mask transform is unchanged and not used in the pilot; **NOT DONE** | specify it, including the mask encoding and interpolation; note that the Milestone 2 gate used bilinear mask resizing with a "value == 1" rule |
| C8 | Repository records still say "Milestone 3 will not start before the review" and "± 1 open" | [MILESTONE2_HANDOVER.md:9](MILESTONE2_HANDOVER.md); [VERIFICATION.md:171](VERIFICATION.md) | D16 (APPROVED WITH CONDITION): the supervisor's dated written confirmation of S1–S6 is required before Stage 6 (D21); **NOT MET**; then a dated decision log | — (not a protocol matter) |
| C9 | Mandatory CI runs legacy scripts that regenerate tracked outputs | `.github/workflows/verify.yml`; §14 | D13 (APPROVED): mandatory CI non-mutating; legacy reporting in a separate workflow with isolated outputs; implemented in Stage 3 | — (not a protocol matter) |
| C10 | D17 keeps raw artifacts outside Git, while Milestone 2 committed per-image scores | [MILESTONE2_FINAL_REPORT.md:101](MILESTONE2_FINAL_REPORT.md); D17 | **resolved by D22 (APPROVED):** compact per-image score tables in Git, as in Milestone 2; bulky items outside Git, listed in a manifest with hashes and locations; exact list R5 (APPROVED WITH CONDITION) | — (not a protocol matter) |
| C11 (rev. 5) | VisA licence metadata: according to the reviewer, the primary sources (Amazon Science repository, AWS Open Data Registry) give CC BY 4.0, and a third-party Anomalib description conflicts | §7.4 | R8 (APPROVED WITH CONDITIONS): primary sources followed; discrepancy recorded; attribution, licence reference and modifications recorded; minimum evidence shared | — (not a protocol matter) |

None of the revision 4 rulings changes a frozen protocol value. D18 defines a pixel grid and an order that the protocol does not fix, and D21 sets an order of stages. So revision 4 adds **no protocol amendment**. Revision 5 adds none either: R1–R8 change no frozen value, and the pilot mask pipeline is opt-in and leaves the gate path unchanged.

## 20. GO/NO-GO recommendation

Revision 6, recalculated after D1–D22, R1–R8, V1 and V2. Revision 7: gate statuses restated as in §17; no decision changed.

| Next step | Recommendation | Conditions met | Conditions still open |
|---|---|---|---|
| Stage 3: implementation and fake-data tests | **GO after the plan-only commit** | all decisions D1–D22, R1–R8, V1 and V2 taken by the delegated reviewer, and no item is open. The code can follow them: shift loader, mask pipeline, output manifest, disk gate and SCR bootstrap. D16 and D19 do not gate this stage: no benchmark data is read (D21) | the plan-only commit of this file, with the user's explicit authorization, before any code. During the stage, the default PatchCore path and the gate config hash stay unchanged |
| Stage 4: synthetic-only software and resource checks | **GO after Stage 3**, subject to its synthetic software and resource checks | D1 and D12 decided. It requires **neither** the supervisor's written confirmation **nor** the OSF registration: it uses no benchmark image, mask, CSV or annotation (D21, R2) | Stage 3 complete (code, fake-data tests, report). Its own checks: the synthetic software run passes, and the machine has enough free memory for the synthetic test itself, ≈ 4.2 GB committed for a core object and ≈ 5.3 GB for capsules (estimates), against 2.80 GB available in the 30 December snapshot. If memory is short, the test is reported as **BLOCKED — resource constraints** (D12) |
| Stage 5: written supervisor confirmation and OSF registration | **PENDING**: actions of the supervisor and the user | — | **D16 written confirmation: NOT MET**; **D19 OSF registration: NOT DONE**; before them, Stage 4 reported and the capsules decision recorded (D1), and the freeze commit (needs authorization) |
| Stage 6: first real-data access, preflight, authorized pilot | **NO-GO** until Stage 5 is complete and all real-data preflight and resource gates pass | — | **D16 written confirmation: NOT MET**; **D19 OSF registration: NOT DONE**; explicit authorization for each step 6a–6e; mask-encoding inspection (R3), crop check (D20, R4) and visual check with reviewer inspection (D11): **NOT DONE**; disk gate on the output volume (R6); resource gate per object (≈ 5.3 GB of commit needed for a core object, ≈ 6.6 GB for capsules, against 2.80 GB measured; estimates) |
| Real-lighting part | **BLOCKED** | — | C5 |

Expected best outcome for Milestone 3, stated in advance (D15, APPROVED): **PARTIAL** (synthetic part executed; real lighting BLOCKED).

## Appendix A. What does not exist yet (to implement in Stage 3)

| Need | Exists today? |
|---|---|
| `channel_drift`, `ranking_calibration_losses`, `oracle_threshold`, bootstraps | yes, unit-tested, unused by any script |
| Per-layer raw-map statistics (sums, sums of squares) | no |
| Milestone 3 group builder for MVTec AD / VisA (bank, source_calibration, target_pool, test) | building blocks only (`split_scenes`, `check_manifest`) |
| Shifted dataset loader for the Milestone 2 PatchCore pipeline, with the D18 order (shift after CenterCrop(224)) | no (`shifts.apply_shift` exists; the v1 loader `imaging.py` belongs to the old pipeline and shifts before resizing) |
| Pilot runner with run log (`runlog.py`), raw scores and manifests, hashes and locations of outside-Git files (D22), and a guard refusing MVTec AD and M2AD (D2) | no (`reproduce_patchcore.py` is the gate runner) |
| QR1/QR2 analysis script and tables (D3, D4 image-level paired bootstrap, D8 SCR, D9 criteria, D15 statuses) | no (`lighting_drift.py`, `drift_localization.py` are v1, other drift index) |
| Mask-only crop-check tool with raw mode and value-set inspection (R3), the opt-in nearest-neighbour pilot mask pipeline (R4) and synthetic encoding tests | no |
| Git manifest of outside-Git files with SHA-256 and location (R5); disk gate on the output volume (R6) | no |
| Git table of drift sufficient statistics: μs, σs, μt per object, seed, layer, channel and condition (V2) | no |
| VisA attribution, licence reference and modification record (R8) | no |
| Visual-preflight renderer: contact sheets and contrast ratio (D11) | no |
| Synthetic memory test harness (D12) | no |

## Appendix B. Files inspected for this draft

`docs/PROTOCOL.md`, `docs/VERIFICATION.md`, `docs/AUDIT.md`, `docs/MILESTONE2_FINAL_REPORT.md`, `docs/MILESTONE2_HANDOVER.md`, `docs/NEXT_STEPS.md`, `docs/chunk03.md`, `docs/chunk05.md`, `docs/chunk06.md`, `docs/chunk08.md`, `docs/chunk10.md`; `configs/protocol_v2.2.toml`, `configs/protocol.toml`, `configs/datasets.toml`; `src/lightshift/{metrics,shifts,splits,conformal,config,patchcore,paths}.py`; `tests/test_metrics.py`; `experiments/{evaluate_pilot,summarize_categories,paired_tests,lighting_drift,grid_calibration_study,make_report}.py` (inputs and outputs only); `.github/workflows/verify.yml`; `results/reproduction/*/scores.csv` (label counts only); git history of the v1 pilot files. Revision 2 added `src/lightshift/imaging.py`, `experiments/build_features.py` (shift order), `experiments/verify_datasets.py` (VisA mask check) and `results/datasets/visa_check.json` (status and counts only). Revision 4 added, as code only, `experiments/reproduce_patchcore.py` (mask binarization, l. 106, 135, 149), `src/lightshift/patchcore.py` (`mask_transform`, l. 114-119), `src/lightshift/shifts.py` (blur, l. 77-78) and PROTOCOL.md §5 (no order or pixel grid stated). Revision 5 read, from the repository only, the VisA licence notes in `docs/chunk04.md:24` and `docs/chunk10.md:96`, and the perspective and shade code in `src/lightshift/shifts.py` (l. 24-32, 79-93). No dataset image, mask, CSV or metadata file was read.
