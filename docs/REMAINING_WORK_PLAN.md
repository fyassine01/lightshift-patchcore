# Remaining work, in order

State on 1 January 2027. Status of every requirement: [TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md). This plan
changes no frozen rule and starts nothing by itself.

## 1. Done in this phase (synthetic only)

| Study | Result | What it does not show |
|---|---|---|
| **Allocation study (protocol rule P3).** Not part of QR3: a separate study. The synthetic QR3 run was already complete | 4,590 records run, 0 NOT RUN (1 January), same settings as the run interrupted on 30 December (seeds 0–2, 3 draws). Records match the design exactly | Nothing about real images. 3 draws and 3 seeds are far below the protocol's 200 draws and 5 seeds |
| **QR4 sample-size study** | 1,900 records run and 15 NOT RUN, 5 seeds × 20 draws (1 January). The 180 records of 30 December are reproduced exactly (difference 0) | Same |

**P8 dry run.** At n = 50 no B2+B3 allocation was accepted (mean FPR 0.120 to 0.142, limit 0.120). This is expected from
so little data: with the same sizes (3 synthetic sets, 20 normal test images each), a simulated threshold that is
perfectly valid still exceeds the limit in about 30 % of studies. The dry run selects nothing.

**Resource gate.** The repository's own gate (`resources.resource_gate`, rules D12 and R6) passed before each of the 7
batches of at most 3 processes: 4.31 GB of commit memory needed, measured peak 1.15 GB per process. This gate covers
these toy runs only, **not** the real pilot.

**Exploratory study on real VisA images (1 January 2027).** Run at the user's request, on four objects that are not the
pilot's, before D16 and D19. It does not replace the pilot and selects nothing; any OSF registration must disclose it.
Results: [RAPPORT_VISA_EXPLORATOIRE.md](RAPPORT_VISA_EXPLORATOIRE.md). The v2 API can now serve the real WRN50
([ENGINEERING_GUIDE.md](ENGINEERING_GUIDE.md), section 6).

## 2. Synthetic work that is not blocked

Each task needs the user's go-ahead for code changes, and nothing else. `configs/study_next.toml` is a draft, not a
frozen protocol; adding sections to it changes no protocol rule.

| Order | Task | Covers | Files |
|---|---|---|---|
| S1 | Coreset and single-family ablations: **done on 1 January 2027**, synthetic data only (§3) | A2, A4 | `study/design.py`, `study/runner.py`, `study/schemas.py`, `study/tables.py`, `methods/invariant_bank.py`, `methods/pipeline.py`, `configs/study_next.toml`, `experiments/next_study.py`, tests |
| S2 | Layer ablation: **done on 1 January 2027**, synthetic data only | A1 | Same, plus a two-level toy backbone in `methods/toy.py` |
| S3 | Missing metrics in the study records: AU-PRO at 0.30 and 0.05, AP with the defect rate, F1: **done on 1 January 2027**, synthetic data only ([METRICS.md](METRICS.md)) | QR3, PDF §4.4 | `study/runner.py`, `study/schemas.py`, tests |
| S4 | Comparator interface: **done on 1 January 2027**, synthetic data only ([COMPARATORS.md](COMPARATORS.md)). One record format for an external method. **No external method was trained, run or compared** | C1, C2 (interface only) | `study/comparators.py`, `study/schemas.py`, `study/tables.py`, tests |
| S5 | WRN50 timing with random weights on images made in memory | QR5 | `experiments/`, after its own resource gate |

### S2. Layer ablation: design (done on 1 January 2027)

Evidence: [VERIFICATION.md](VERIFICATION.md), section "Task S2". The run uses vanilla PatchCore only (one factor at a time), so 48
cells. D-ABL-layers is still open: the common number of vectors is a working choice for synthetic runs. Real run: NOT RUN.

- Three settings: layer2, layer3, both. One factor changes at a time; everything else stays at the reference.
- `PatchCoreConfig(layers=…)` already accepts one layer. Checked with random weights: layer2 and both layers give 784
  patches per image, layer3 alone gives 196.
- So 1 % would give layer3 a bank four times smaller. Proposed rule: the same number of vectors in all three (D-ABL-layers).
- B2's source statistics must come from the same layer setting.
- Accepted when: the three settings run on all 16 conditions, the records carry the layer setting and equal bank sizes, and
  one test runs the real `PatchCore` class with a single layer and random weights.

### Comparators against the PDF

| PDF requirement | What exists | Gap | Proposal |
|---|---|---|---|
| A model of a different kind | v1 Gaussian (PaDiM-type) model, same pretrained features, bottle only | Not EfficientAD or Reverse Distillation, not under the protocol | Ask the supervisor whether v1 counts; plan Reverse Distillation |
| A recent adaptation method | v1 simplified Sinkhorn method, one condition | Not a faithful reproduction | ADShift/GNL, whose code is public |
| — | T1 to T4, implemented and tested | They answer neither requirement | Keep as extra baselines |

Both proposals need training, so they need an authorization, a GPU and a licence check of the code first.

## 3. Task S1 (done on 1 January 2027)

All nine criteria below are met. Evidence: [VERIFICATION.md](VERIFICATION.md), section "Task S1". The real-data runs of A2 and A4
are still NOT RUN, and D-ABL-coreset and D-ABL-B1-seen are still open. The text below is the plan as it was approved.

**Goal.** Make ablations A2 and A4 runnable in the current study, on synthetic data only.

**Design (one factor at a time):**

| Ablation | Cells | Run | NOT RUN |
|---|---:|---:|---:|
| A2: 1 %, 10 %, 25 % × vanilla, B1 (leave one family out) × 16 conditions | 96 | 96 | 0 |
| A4: 5 single-family banks × 5 test families × 3 levels | 75 | 60 | 15 (the bank contains the tested family, rule P13) |
| A4: 5 single-family banks on the reference condition | 5 | 5 | 0 |

Vanilla and leave-one-family-out B1 at the same size come from A2 and serve as the A4 comparison. A4 uses the synthetic
runner's current size, 10 %: the toy bank has 768 candidate vectors, so 1 % leaves only 7.

**Code changes.** `Cell` and the records get two optional fields, the coreset percentage and the B1 families. The bank
builder accepts an explicit family list. Today `leave_one_family_out` raises an error when the tested family is not in the
list, so that path needs its own check, still through `check_unseen`.

**Known trap.** The runner caches fitted detectors by seed, method and tested family only (`runner._Cache`). Without the
coreset size and the bank families in that key, the study would silently reuse the wrong bank.

**Accepted when all of these hold:**

1. `next_study.py --plan` reports exactly the counts above.
2. A test fails if two cells that differ only by coreset size or bank families share a cached bank. In every A2 pair, vanilla and B1 have the same number of bank vectors, equal to `int(source patches × percentage)`. A
   test reads this from the records.
3. A bank is never scored on a family it contains. The 15 pairs are NOT RUN with the P13 reason, and a test shows that
   forcing one raises `ShiftLeakError`.
4. Records written before the change still validate, and the 30 December QR3 and QR4 values are reproduced exactly.
5. `--dataset` still refuses everything except `synthetic`.
6. The full test suite has no failure, and the run records 0 protected-path events.
7. Before the full run, a one-seed probe measures the peak memory and the resource gate passes.
8. The frozen protocol files, the plan (revision 7) and `results/` are byte-identical before and after.
9. Tables carry the synthetic-data banner, and no conclusion is drawn from them.

## 4. Work that waits for a person or an authorization

| Order | Action | Who | Unblocks |
|---|---|---|---|
| P1 | **Done on 1 January 2027:** M3 and M4 work committed and pushed | user | OSF commit hash; CI; a copy outside this machine |
| P2 | Written confirmation from the supervisor (D16; the user reports an oral validation on 1 January 2027), including GO/NO-GO 1 (± 2 or ± 1) | supervisor | Real pilot; reproduction status |
| P3 | OSF registration (D19) | user | Real pilot |
| P4 | Decisions D-ABL, D-COMP, D-EXT and the earlier open ones | delegated reviewer, supervisor | Real ablations, comparators, external validation |
| P5 | Docker build | user (downloads) | D1 |
| P6 | Name the peer team | user, supervisor | GO/NO-GO 3 |

Real-data order, each step authorized separately: VisA pilot (QR1, QR2) → hypotheses fixed and deposited → VisA
selection (P7, P8, P21) and GO/NO-GO 2 → main study, ablations and comparators → external validation → report → peer
reproduction (GO/NO-GO 3).

## 5. Gates before any heavy run

- **Real pilot:** commit memory ≥ 5.65 GB (D12) and free disk ≥ 7.08 GB (R6), measured just before the launch. Recent
  readings are above both, but a reading is not a passed gate: D16 and D19 come first, and the gate runs in step 6d.
- **Capsules:** still BLOCKED. It needs a new synthetic check with at least 5.30 GB available, before the plan is registered.
- **Any other WRN50 run:** probe first, then the gate with the measured peak.
