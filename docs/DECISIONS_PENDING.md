# Open scientific decisions (for the delegated review)

Status: **nothing on this page is decided or frozen.** Each section states the question, what the code
does today, the options, the technical evidence and a recommendation. The code keeps every option
selectable, so the reviewer's choice changes a configuration value, not the implementation.

Evidence is produced by `python experiments/decision_evidence.py --out <dir>` (E1–E6). It reads only
`configs/` and synthetic arrays; no benchmark file. E2 and E3 describe **synthetic data** and do not
predict VisA, MVTec AD or M2AD behaviour. The numbers below come from the run of 2026-12-30
(16:25 UTC, exit 0, under the benchmark-access audit hook: 0 protected-path events); its JSON is archived
in `%USERPROFILE%\lightshift-ref\stage4_run2_2026-12-30\validation_window\` (not in the repository).
**All E2, E3, E5 and E6 numbers are synthetic or analytic; E1 uses random tensors.**

Decision owner: the delegated reviewer (ChatGPT, under a delegation **reported by the user**; no written record
of it exists in the repository). Nothing here is a supervisor decision.

| # | Decision | Current code value | Delegated reviewer, preliminary direction (2026-12-30) |
|---|---|---|---|
| D-B2-space | Feature space of B2 | 1024-d PatchCore embedding | Embedding primary; raw layer2/layer3 alignment a separate ablation. Final only after shapes, observation counts and the E1 residual are reported (below) |
| D-B2c-λ | B2c shrinkage λ | none (must be passed); API 0.1 labelled DEMO | No λ from synthetic data; configurable; selected on VisA dev only when authorized; API 0.1 stays labelled demo |
| D-B2b-src | B2b source threshold | source-calibration images normalised | Normalise source-calibration images with exactly the transformation applied to test images |
| D-QR4 | QR4 sample-size grid | spec grids + authorization grid, infeasible cells NOT RUN | Keep the CDC's separate B2 and B3 grids; the P3 allocation study stays separate |
| D-B1-shade | B1 shading directions | one direction (protocol) | One protocol direction for the main study; extra directions an optional ablation, subject to protocol authorization |
| D-API-alloc | API B2/B3 split default | n_cal = max(9, ⌈n/2⌉), labelled demonstration default | Real calibration must follow the frozen QR3/P3 allocation; the demo default is not a scientific setting |
| D-α | API α | restricted to 0.10 (protocol) | Keep fixed at 0.10 |
| D-B1-ref | B1 bank at the reference condition | all families | Keep all families; mark the reference condition's special status explicitly |
| D-QR3-equal-n | Equal target budget across methods in QR3/QR6/baselines | `design.allocation`: one n for every method (P3) | **none yet** (added 2026-12-30, after the earlier directions) |
| D-T1-budget | T1 bank size | no default; synthetic run uses `vanilla` | **none yet** |
| D-T2-mode | T2 target patches: append or re-coreset | no default; synthetic run uses `append` | **none yet** |
| D-B2m-weight | B2m (exploratory mixed) target weight w | no default; synthetic run uses 0.5 | **none yet** |
| D-T4-rule | T4 constant and std estimator | k = 3, ddof = 1 (docs/chunk05.md "mean + 3 std") | **none yet** |
| D-P12-alloc | Allocation of the P12 main comparison | not chosen: waits for the P7/P8 VisA selection | **none yet**; the selection itself is frozen protocol (P7, P8) |

These directions are **preliminary**: they are recorded here as the delegated reviewer's, they are not
supervisor decisions, and they are not frozen until the reviewer freezes them. The code's own
recommendation in each section below agrees with them; where the reviewer asked for more evidence, the
section gives it.

---

## D-B2-space: feature space of B2

**Question.** Is B2 (a, b, c) applied to the raw backbone maps (layer2 512 channels + layer3 1024
channels = 1,536) or to the 1,024-d PatchCore embedding (after 3×3 aggregation, upsampling and
adaptive average pooling)?

**Today.** `lightshift.methods.pipeline` aligns the embedding that `PatchCore.embed` returns, i.e. the
same vectors that enter the coreset and the kNN. The legacy `src/lightshift/calibration.py` (archived
v1) worked on the 1,536 raw channels. The M3 drift statistic uses the raw maps plus the embedding.

**Evidence E1.** Exact check through `lightshift.patchcore.embed_feature_maps` on random tensors: a
per-channel affine map on the raw maps, followed by the embedding, compared with the best
per-dimension affine fit of the embedding. Relative residual: **0.229** (control: an affine map applied to the embedding itself is recovered with residual 5.3e-15; raw shapes [2, 512, 28, 28] and [2, 1024, 14, 14], embedding [1568, 1024], 2 images x 784 patches = 1568 fitted vectors). Non-zero means the two
placements are not equivalent (the embedding's adaptive pooling mixes the two layers' channels), so
the choice matters. Covariance size for B2c: 1,536² ≈ 2.36 M entries (raw) vs 1,024² ≈ 1.05 M (embedding).

**Options.**
1. Embedding (today). Aligns exactly what is scored; one statistic per bank vector; smaller CORAL matrix.
2. Raw maps. Closer to the IBN-Net argument (style in channel statistics, mostly layer2; docs/chunk02.md
   claim 1); needs a hook before aggregation; a second code path in `PatchCore.embed`.

**Recommendation.** Option 1 for the main study, because the threshold, the bank and the alignment then
share one space, and option 2 as a named ablation if the reviewer wants the IBN-Net hypothesis tested.
Option 2 is not implemented yet (estimated: a backbone wrapper that applies the alignment before
`embed_feature_maps`, plus tests).

## D-B2c-λ: CORAL shrinkage

**Question.** Which λ in `(1−λ)C + λ·tr(C)/D·I + εI`? docs/AUDIT.md W14 says "chosen on VisA".

**Today.** `CoralAlignment` has no default and refuses `None`. The API's `b2c_shrinkage = 0.1` is a
demo value, labelled as such in `Settings`.

**Evidence E2.** Relative Frobenius error of the estimated C^{-1/2} against the truth, D = 1,024,
spectrum 1/k (condition number 1,024), for n target images and two effective-sample assumptions
(784 independent patches per image, optimistic; 49, pessimistic because neighbouring patches are
correlated):

| patches / image | n images | samples | λ = 0 | λ = 0.01 | λ = 0.1 | λ = 0.3 | λ = 1 | best grid λ | Ledoit-Wolf λ |
|---|---|---|---|---|---|---|---|---|---|
| 784 | 1 | 784 | 20.917 | 2.095 | 0.406 | **0.321** | 0.538 | 0.3 | 0.0481 |
| 784 | 5 | 3920 | 0.324 | 0.286 | **0.196** | 0.325 | 0.543 | 0.1 | 0.0088 |
| 784 | 10 | 7840 | 0.194 | **0.175** | 0.175 | 0.323 | 0.541 | 0.01 | 0.0047 |
| 784 | 20 | 15680 | 0.127 | **0.116** | 0.168 | 0.324 | 0.541 | 0.01 | 0.0023 |
| 49 | 1 | 49 | 42.186 | 4.115 | 0.741 | **0.329** | 0.538 | 0.3 | 0.4463 |
| 49 | 5 | 245 | 37.667 | 3.629 | 0.634 | **0.329** | 0.539 | 0.3 | 0.1317 |
| 49 | 10 | 490 | 31.163 | 2.919 | 0.501 | **0.329** | 0.545 | 0.3 | 0.0622 |
| 49 | 20 | 980 | 9.760 | 1.531 | 0.354 | **0.322** | 0.541 | 0.3 | 0.0371 |

Reading (synthetic spectrum): with 784 independent patches per image the best grid λ goes 0.3 → 0.1 → 0.01–0.1 → 0.01 as n grows from 1 to 20; with 49 effective patches it stays at 0.3 for every n. With few images, the unshrunk estimate (λ = 0) is far from the truth; some shrinkage reduces
the error, and the best λ moves with n. The real spectrum of WRN50 embeddings under VisA lighting is
unknown, so these values only show that λ must be chosen per budget, not which value.

**Options.** (a) fixed λ from a VisA dev grid {0.01, 0.1, 0.3, 1}; (b) Ledoit-Wolf λ estimated per
calibration from the correction images (data-driven, no tuning, but adds variance at n ≤ 5);
(c) λ per budget n from the VisA grid.

**Recommendation.** (a) or (c) selected on VisA dev only (never on the test products), with the
Ledoit-Wolf λ reported next to it as a reference. Freeze before any QR3 run.

## D-B2b-src: B2b and the source threshold

**Question.** Without B3, B2b methods use the source threshold. Are the source-calibration images
normalised by B2b before scoring (as the test images are), or scored raw?

**Today.** Normalised (`Detector.fit_source` applies B2b to source-calibration images).

**Evidence E3.** Toy pipeline at the reference lighting, 10 seeds, 19 source-calibration images,
α = 0.10 (expected FPR if the threshold is consistent: 0.100). Mean FPR on 100 normal test
images: normalised calibration **0.098**, raw calibration **0.052**. Synthetic textures and a toy
backbone: this shows only whether the threshold and the test scores live in the same feature space.

**Recommendation.** Keep the normalised version: it is the only one where the conformal guarantee at the
reference lighting holds by construction (calibration and test scores come from the same map).

## D-QR4: sample-size grid

**Question.** Which n values for the QR4 curves?

**Today.** `configs/study_next.toml` keeps three grids: the spec's B2 grid {0, 1, 2, 5, 10, 20}, the
spec's B3 grid {9, 19, 30, 50}, and the grid quoted in the parallel-development authorization
{0, 1, 5, 20, 50}. Cells that the frozen rules forbid are generated and reported NOT RUN.

**Evidence E4** (α = 0.10, minimum calibration 9, pilot target pool 80, M2AD rule M8):

| n | spec B2 grid | spec B3 grid | authorization grid | protocol P3 | B3 alone feasible | B2 + B3 feasible | pool rule (n + 10 ≤ 80) | M2AD rule M8 |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | no | yes | no | no | no | yes | not in M8 |
| 1 | yes | no | yes | no | no | no | yes | not in M8 |
| 2 | yes | no | no | no | no | no | yes | not in M8 |
| 5 | yes | no | yes | no | no | no | yes | not in M8 |
| 9 | no | yes | no | no | yes | no | yes | not in M8 |
| 10 | yes | no | no | yes | yes | yes | yes | RUN |
| 19 | no | yes | no | no | yes | yes | yes | not in M8 |
| 20 | yes | no | yes | yes | yes | yes | yes | RUN |
| 30 | no | yes | no | yes | yes | yes | yes | NOT RUN |
| 50 | no | yes | yes | yes | yes | yes | yes | NOT RUN |

**Recommendation.** Use the spec grids (docs/chunk03.md): B2 curve at a fixed n_cal = 20, B3 curve with
B2 off. The authorization grid's n = 0, 1, 5 cannot carry a B3 threshold (< 9) and n = 50 is NOT RUN on
M2AD under M8; keep it only if the reviewer wants it reported as such. Main allocation study stays P3
{10, 20, 30, 50}; QR4 curves are exploratory.

## D-B1-shade: shading directions

**Question.** The protocol's shade family uses one direction (left to right). Should B1 also augment
with the three other directions?

**Today.** One direction; `shade_directions` accepts all four for an ablation.

**Evidence E6.** Share of shade augmentations in the B1 pool at a fixed bank budget:

| test family (left out of B1) | shade directions | augmentations in the pool | shade share |
|---|---|---|---|
| brightness | 1 | 12 | 0.25 |
| brightness | 4 | 21 | 0.57 |
| gamma | 1 | 12 | 0.25 |
| gamma | 4 | 21 | 0.57 |
| contrast | 1 | 12 | 0.25 |
| contrast | 4 | 21 | 0.57 |
| temperature | 1 | 12 | 0.25 |
| temperature | 4 | 21 | 0.57 |
| shade | 1 | 12 | 0.00 |
| shade | 4 | 12 | 0.00 |

(For the test family shade, shade itself is left out of the B1 bank, so its share is 0.)

Reading: adding directions does not change the bank size (the budget is fixed) but raises the shade
share of the pool, so other families get fewer bank rows. If test shading only ever goes left to
right (frozen protocol), extra directions cannot help on the synthetic shade family and may dilute
the others; they matter only for real lighting (BLOCKED).

**Recommendation.** Protocol direction for the main study; four directions as an ablation, and only
when the test set contains other directions.

## D-API-alloc: default B2/B3 split in the API

**Question.** When a calibrator gives n checked target images and no split, how many go to B2
(correction) and how many to B3 (calibration)?

**Today.** n_cal = max(9, ⌈n/2⌉), the rest to B2; `n_correction` may be passed explicitly. B2b uses no
correction images.

**Evidence E5.** FPR over calibration draws follows Beta(n_cal+1−k, k); its spread depends only on
n_cal:

| n_calibration | k | mean FPR | 5th percentile | 95th percentile |
|---|---|---|---|---|
| 9 | 9 | 0.100 | 0.006 | 0.283 |
| 10 | 10 | 0.091 | 0.005 | 0.259 |
| 11 | 11 | 0.083 | 0.005 | 0.238 |
| 12 | 12 | 0.077 | 0.004 | 0.221 |
| 13 | 13 | 0.071 | 0.004 | 0.206 |
| 14 | 14 | 0.067 | 0.004 | 0.193 |
| 15 | 15 | 0.062 | 0.003 | 0.181 |
| 16 | 16 | 0.059 | 0.003 | 0.171 |
| 17 | 17 | 0.056 | 0.003 | 0.162 |
| 18 | 18 | 0.053 | 0.003 | 0.153 |
| 19 | 18 | 0.100 | 0.019 | 0.226 |
| 20 | 19 | 0.095 | 0.018 | 0.216 |
| 21 | 20 | 0.091 | 0.017 | 0.207 |
| 22 | 21 | 0.087 | 0.016 | 0.198 |
| 23 | 22 | 0.083 | 0.016 | 0.190 |
| 24 | 23 | 0.080 | 0.015 | 0.183 |
| 25 | 24 | 0.077 | 0.014 | 0.176 |
| 26 | 25 | 0.074 | 0.014 | 0.170 |
| 27 | 26 | 0.071 | 0.013 | 0.164 |
| 28 | 27 | 0.069 | 0.013 | 0.159 |
| 29 | 27 | 0.100 | 0.029 | 0.202 |
| 30 | 28 | 0.097 | 0.028 | 0.195 |

The same n_calibration gives the same row for n = 20 and n = 30 (the full per-n tables are in the JSON). The mean FPR is a **sawtooth** in n_calibration: k = ⌈(n_cal + 1)(1 − α)⌉ equals n_cal for n_cal = 9 … 18, so the threshold is the largest score and the mean FPR is 1/(n_cal + 1) (0.100 down to 0.053); at n_cal = 19 k drops to 18 and the mean FPR is back at 0.100. For n_cal = 9 … 18 the threshold is therefore the largest calibration score: lower mean FPR, higher threshold, lower recall. The P8 rule (maximize mean recall subject to mean FPR ≤ α + margin) consequently favours, all else equal, the n_cal values where k < n_cal (19, 20, 29, 30, …). That is a property of the conformal rank, not of the correction, so any P8 selection must be read with this table next to it (also in the synthetic dry run).

**Recommendation.** Align the default with whatever the QR3/P3 study freezes (today's draft proposes
n_corr = 10, n_cal = 20 for 30 images), so the service never runs an allocation that the study did not
evaluate. Until then keep the current default; every calibration record and response states the split.

## D-α: α in the API

Today restricted to the protocol value 0.10 (`Settings.allowed_alphas`); other values → 422. Any other
α would give thresholds whose minimum calibration size and FPR distribution the study did not evaluate.
Recommendation: keep.

## D-B1-ref: B1 bank at the reference condition

At the unshifted reference condition there is no test family to leave out, so the B1 bank uses all
families. This is not circular (the test images are unshifted), but the reference-condition B1 bank is
then not the bank used for any shifted test family. Recommendation: keep, and report it in the QR3
table notes.

## Decisions added on 2026-12-30 (Milestone 4 code, synthetic only)

None of these has a reviewer direction yet. Each value used in the synthetic run is stored in
`configs/study_next.toml` (`[baselines]`, `parameters_status = "preliminary"`) and recorded in every run
configuration as "synthetic-run values, not selected"; `design.check_study` refuses `"frozen"`.

### D-QR3-equal-n: the same target budget for every method

**Question.** The earlier QR3/QR6 drafts gave B3-only methods n_cal = 20 and B2 + B3 methods 10 + 20 = 30
images, which compares methods at different target budgets. Frozen protocol P3: "Every method gets
the same n images, the simple baselines included"; P12 compares B2 + B3 with "B3 only (all n to calibration)".

**Today.** `lightshift.study.design.allocation` splits ONE total n = n_correction + n_calibration (30 in
the draft): correction + threshold methods use (10, 20); threshold-only methods (B3, B2b + B3, T3 + B3,
T4, B3-tol) use (0, 30), i.e. P4's "calibration only"; correction-only methods (B2a, B2c, B2m, T1, T2)
use (30, 0). A test checks that every QR3 cell with a target group has n = 30.

**Options.** (a) today's rule; (b) give threshold-only methods n_cal = 20 and leave 10 images unused
(same calibration size, unequal budget: contradicts P3).

**Recommendation.** (a): it is the frozen P3 rule; (b) can be reported as a sensitivity table only.

### D-T1-budget: T1 bank size

**Question.** T1 ("bank built only from the n target normal images", docs/chunk05.md) has no size in the
documents. **Options.** `vanilla`: as many rows as the vanilla source bank (equal memory and latency),
capped at (target patches − 1); `percentage`: the vanilla coreset percentage of the target patches
(far smaller bank). **Recommendation.** `vanilla` for the main table (memory parity is how B1 is
compared with vanilla: the same coreset budget, as the project brief requires for B1), `percentage` as a footnote.

### D-T2-mode: T2 target patches

**Question.** T2 (source bank + target patches; "the baseline to beat", docs/chunk10.md) can append a
target coreset to the bank or rebuild one coreset of source ∪ target at the vanilla size.
**Options.** `append`: bank grows (recorded in `correction_record.rows`, QR5 reports the cost);
`vanilla`: equal memory, but target patches compete with source ones for rows. **Recommendation.**
`append` as the literal reading of "source bank + target patches", with `vanilla` as the equal-memory
variant; both are implemented.

In both T1 and T2 the source threshold is recomputed with the new bank (the threshold must come from the
bank that scores the test images); this is a correctness rule, not a choice.

### D-B2m-weight: exploratory "mixed" B2

**Question.** docs/chunk03.md lists the "BatchNorm, source and target mixed" variant (SPARC). In the
embedding space it is implemented as B2a with pooled moments and a target weight w ∈ (0, 1]
(w = 1 is exactly B2a). With the raw patch counts (source ≫ target) the pooled moments would be almost
the source ones, so w is explicit. **Today.** `EXPLORATORY` methods B2m and B2m + B3, outside the frozen
16-combination ablation and refused by the API. **Recommendation.** Keep exploratory; if the reviewer
wants it in a table, choose w on VisA dev (P7), never on the test products.

### D-T4-rule: mean + 3 std

T4 uses the target calibration group with k = 3 and the sample standard deviation (ddof = 1), minimum
2 images. It is not conformal and gives no FPR guarantee; it is reported to show what B3 adds. Open:
whether k = 3 is fixed (documents) or whether a Gaussian-quantile k for α = 0.10 (≈ 1.28) is also wanted
(it would be a new, unregistered baseline).

### D-P12-alloc: allocation of the main comparison

P12 compares B2 + B3 with B3 only at n = 20. Which (n_correction, n_calibration) B2 + B3 uses is fixed
by the frozen P7/P8 selection on VisA, which is not authorized yet. The code generates the full P3/P4
allocation study (`design.allocation_cells`: budgets {10, 20, 30, 50}, the protocol n_calibration grid,
B3 only as the control) and applies the P8 rule to it in a **synthetic dry run**
(`p8_selection_dry_run.json`); that dry run never writes `configs/visa_selection.json` and selects nothing
for the study. P21 (`require_frozen_selection`) keeps any real run from starting without the frozen
selection file.

## Questions added on 1 January 2027 (ablations and comparators of the project brief)

None is decided. They come from the gap analysis in [TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md); the plan that
depends on them is [REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md).

| # | Question | Options | Recommendation |
|---|---|---|---|
| D-ABL-layers | Bank size when one layer is used. layer3 alone has 196 patches per image, layer2 alone and both layers have 784, so 1 % gives a layer3 bank four times smaller | (a) 1 % of each setting's own patches; (b) the same number of bank vectors in all three | (b) as the main table: [chunk05.md](chunk05.md) fixes the number of patches, not the percentage. (a) as a note |
| D-ABL-coreset | Coreset sizes with B1 | The vector counts that 1 %, 10 % and 25 % give **without** B1, reused with B1 | This is what chunk05 asks for; only the wording needs approval |
| D-ABL-B1-seen | B1 with one family, tested on that same family. The PDF asks for "one family at a time"; frozen rule P13 refuses a bank that contains the tested family | (a) report only the 20 unseen pairs, mark the 5 seen pairs NOT RUN (P13); (b) also report the seen pairs as a labelled diagnostic, which needs a protocol amendment | (a): it changes no frozen rule |
| D-COMP-family | Model of a different family | Reverse Distillation; EfficientAD; the v1 Gaussian (PaDiM-type) model | Reverse Distillation (chunk05). The supervisor decides whether the v1 model is enough |
| D-COMP-adapt | Recent adaptation method | ADShift/GNL (public code); the v1 simplified Sinkhorn method; SPARC reimplementation | ADShift (chunk05). Needs training, so a GPU and an authorization |
| D-COMP-aug | A tested lighting family that an external method already saw in its training augmentations. P13 covers B1 banks only | (a) NOT RUN, as for B1; (b) run and flag it (`tested_family_seen`) | **none yet**; the record format shows the overlap and decides nothing ([COMPARATORS.md](COMPARATORS.md)) |
| D-EXT | External validation. The PDF names **MVTec AD 2** and its server; the frozen protocol makes **M2AD** the main real-lighting set and MVTec AD 2 complementary | (a) both; (b) M2AD only, with the supervisor's written agreement to the change; (c) neither, and a documented fallback to MVTec AD + synthetic shifts (§8 of the PDF) | (a) or (b); the supervisor decides |

## Not covered here (still blocked or out of scope)

- C1/C2 BatchNorm diagnostic: BLOCKED — resource constraints; pretrained BN statistics stay the default.
- Real-lighting robustness, M2AD: BLOCKED (no data on this machine; no download authorized).
- B4: interface and loss only; **not trained**, no weights; no claim about its effect.
- QR6 extra shifts (noise, JPEG): PROPOSED, need protocol v2.3.
