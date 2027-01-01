# DRAFT — NOT REGISTERED. Pre-registration text for LightShift-PatchCore

> **Status: DRAFT, NOT REGISTERED.** No OSF or Zenodo registration exists, and none is claimed. Nothing here
> has been sent to the supervisor. The supervisor has **not** confirmed this text in writing (plan D16: NOT MET),
> and the OSF registration (plan D19) is **NOT DONE**. This file is not an independent timestamp: a Git date is
> set by the author's own computer ([chunk06.md:74](chunk06.md)).
>
> Prepared on 30 December 2026 on branch `milestone-3-pilot`, from the documents cited in each section. It adds
> no scientific choice of its own. Where a value is still open it says **OPEN** and points to
> [DECISIONS_PENDING.md](DECISIONS_PENDING.md) or the plan.

The registration has two parts with different timing:

| Part | What | When (source) | Who acts |
|---|---|---|---|
| A | The frozen Milestone 3 pilot plan and its analysis choices | Stage 5, **before** the first access to any benchmark image, mask, split CSV or annotation ([MILESTONE3_PILOT_PLAN.md](MILESTONE3_PILOT_PLAN.md) §17, D19, D21) | the user registers; the supervisor confirms in writing (D16) |
| B | The six confirmatory hypotheses with numeric criteria and the one main comparison | after the pilot, before the main experiments ("Hypothèses figées et déposées", [chunk08.md:108](chunk08.md); [chunk06.md:76](chunk06.md)) | the user deposits; criteria validated by the supervisor ([chunk03.md:106](chunk03.md)) |

## Part A. Milestone 3 pilot (Stage 5 content)

Register, unchanged:

1. **The plan:** `docs/MILESTONE3_PILOT_PLAN.md`, revision 7, SHA-256
   `5c6416dfb5bc94770159c2c8bf22b87e719846762e5bdb99079ca18846a11dda` (verified unchanged on 30 December 2026).
2. **The frozen protocol:** `configs/protocol_v2.2.toml` (lock `a39069a0…`) and `configs/protocol.toml` v2.1
   (lock `2b07012e…`); both hashes verified MATCH on 30 December 2026.
3. **The analysis code commit.** **Prerequisite not met:** the Milestone 3 analysis code
   (`src/lightshift/pilot/`, `experiments/m3_*.py`) is in the working tree but **not committed**. A commit (which
   needs the user's authorization) must exist and be quoted, with its hash, before the registration.
4. **The pilot's analysis choices,** quoted from the plan: objects cashew, chewinggum, fryum and pipe_fryum
   (capsules **not added**: its D1 resource check did not run, [MILESTONE3_STAGE4_REPORT.md](MILESTONE3_STAGE4_REPORT.md));
   5 seeds; QR1 primary criterion mean Spearman ρ ≥ 0.5 per layer (image AUROC drop), QR1 secondary AU-PRO at
   FPR 0.30 with its own conclusion (D7), QR2 SCR ≥ 0.50 for brightness **and** gamma (D8). D9: these are
   **exploratory operational criteria, not statistical proof**; PASS / FAIL / PARTIAL as in plan §15. The
   oracle threshold of QR2 uses labels for diagnosis only.
5. **What stops the pilot after registration** (plan §17, 6a–6d): a mask encoding that cannot be interpreted
   (R3), crop loss above 5 % for any object (D20, V1), the visual preflight until the delegated reviewer has
   inspected the evidence (D11), or a failed resource gate (D12 memory, R6 disk). Any change is a dated plan
   revision **and** a dated OSF update before the pilot run (§13).
6. **AI-use record (D19):** the delegated reviewer is ChatGPT, under the delegation S6 reported by the user;
   its rulings are the reviewer's, not the supervisor's. The code and documents were written with an AI
   assistant (Claude Code).

## Part B. Confirmatory hypotheses (to deposit after the pilot)

The six hypotheses and their numeric thresholds are the proposals of [chunk03.md:106-115](chunk03.md)
("The numeric thresholds are my proposals. Validate them with your supervisor, then freeze them"). They are
**not validated** yet. English translation of the French table, unchanged in content:

| Question | Hypothesis (to falsify) | Measure |
|---|---|---|
| QR1. Where does the degradation come from? | At fixed severity, the drift of channel statistics stays correlated with the drop in AUROC and AU-PRO (mean ρ ≥ 0.5), and correcting it (B2) reduces this drop | Spearman ρ per severity level, per layer and per category, with bootstrap CI; effect of B2 |
| QR2. Ranking vs calibration? | At least 50 % of the balanced-accuracy loss comes from the threshold, for brightness and gamma shifts | Calibration loss and ranking loss in balanced accuracy (source threshold vs oracle threshold); FPR and recall; AUROC per lighting |
| QR3. Which block helps what? | B2 recovers at least 30 % of the lost AUROC; B3 brings the mean FPR to α or below with a recall loss ≤ 10 points; B1 reduces the AUROC drop at equal bank budget | Full B1 × B2 × B3 design (16 combinations), including unshifted images |
| QR4. How many target images? | B2 reaches 90 % of its maximum gain with 10 images; B3 needs at least 9 images (α = 10 %) or 19 (α = 5 %) | Separate curves: B2 with n ∈ {0, 1, 2, 5, 10, 20}; B3 with n ∈ {9, 19, 30, 50}; at least 20 draws per n |
| QR5. What cost? | B2 and B3 add less than 5 % p95 latency; at constant budget, B1 adds no inference cost but lengthens bank construction | p95 latency CPU/GPU, bank size and construction time |
| QR6. What limits? | Under a perspective change, B2 + B3 recovers less than 20 % of the lost AUROC; the effect under blur is an open question | Extended corruption suite, failure analysis; MVTec LOCO AD if logical anomalies are kept |

Pilot-informed revisions, if any, are made **before** the deposit and listed in it with their reason.

### The one main comparison (frozen protocol P12, [PROTOCOL.md:60-68](PROTOCOL.md), quoted)

- **Treatment:** PatchCore + B2 + B3, with the B2 variant and the allocation selected on VisA.
- **Control:** PatchCore + B3 only, all n images used for calibration.
- **Budget:** n = 20 (primary). Budgets 10, 30 and 50 are exploratory.
- **Primary endpoint:** recall at the calibrated threshold, mean over 200 calibration draws, per category.
- **Acceptance condition:** a method whose mean FPR over draws exceeds α + 0.02 is not accepted, whatever its
  recall (engineering margin P18, not a guarantee).
- **Test:** Wilcoxon signed-rank, two-sided, paired by category, at n = 20.
- **Datasets:** M2AD under the custom single-view cross-illumination protocol (10 categories) and MVTec AD +
  synthetic shifts (15 categories).

**OPEN until the VisA selection (P7, P8, P21):** the B2 variant and the allocation of the treatment. They are
selected on VisA + synthetic shifts only, written once into `configs/visa_selection.json`, and quoted in the
deposit. That selection is **NOT RUN** (real data not authorized). The code applies the P8 rule only in a
synthetic dry run, which selects nothing ([DECISIONS_PENDING.md](DECISIONS_PENDING.md), D-P12-alloc).

### Fixed rules to quote with the deposit (frozen protocol v2.2)

α = 10 % (P1); at least 9 calibration images (P2); every method gets the same n target images, simple
baselines included (P3); allocation grid (P4); correction and calibration disjoint (P5); 200 calibration
draws, at least 20 correction draws (P6); primary metrics FPR vs α and recall at the calibrated threshold
(P9); complementary metrics (P10); specimen-level cluster bootstrap and Holm for exploratory comparisons
(P11); B1 leave-one-family-out (P13); ≥ 5 seeds (P14); all categories reported, failures included (P15);
B3 and B3-tol reported as two methods (P19); LOW SAMPLE flag (P20).

### GO/NO-GO 2 (translated from [chunk08.md:110](chunk08.md))

"The main variant, chosen in advance, improves the main metric on at least 9 of the 12 VisA categories;
otherwise switch to the diagnostic study. Hyperparameters frozen."

### Still OPEN, to settle before the deposit

The scientific parameters listed in [DECISIONS_PENDING.md](DECISIONS_PENDING.md) without a frozen value:
B2 feature space, B2c λ, T1 bank size, T2 mode, B2m weight, T4 constant, and the D-QR3 equal-budget reading.
Each is either frozen by the delegated reviewer (and, where required, confirmed by the supervisor) before the
deposit, or listed in it as exploratory.
