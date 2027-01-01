# Milestones 3 and 4: status, GO/NO-GO and required authorizations

> **Corrected on 1 January 2027** after a reconciliation with the repository. Corrected cells are marked *(corr.)*; §7
> lists each change. The evidence levels below are defined for the handover's scope; the status of each requirement of the
> project PDF is in [TRACEABILITY_MATRIX.md](../../TRACEABILITY_MATRIX.md).

Date: 30 December 2026. Branch `milestone-3-pilot`, HEAD `85a41e4` (main `733f2c4`). **The working tree is not
committed** (no commit, push, merge or branch change was authorized). Plan revision 7, SHA-256
`5c6416dfb5bc94770159c2c8bf22b87e719846762e5bdb99079ca18846a11dda`, verified unchanged; frozen protocol locks
v2.1 `2b07012e…` and v2.2 `a39069a0…` verified MATCH.

Statuses: PASS, FAIL, BLOCKED, NOT RUN, INCOMPLETE. Every row separates six levels:
1. **code** — the code is implemented;
2. **unit** — its unit tests pass;
3. **synth e2e** — the synthetic end-to-end run passes;
4. **resource** — the resource gate passes;
5. **real** — the real-data experiment is completed;
6. **approval** — the approval is obtained.

**Numbering.** In [AUDIT.md](../../AUDIT.md) §4, M3 is the pilot (QR1/QR2) and M4 is "B2 mixed + T1–T4". The handover's
"Milestone 4" is broader: B1–B3 validation, the baselines, QR3–QR6, the API, UI, Docker, CI and MLflow. This
file reports the handover's scope and renames nothing. The M5 items of AUDIT.md (VisA development set, M2AD,
budget grid, 200 draws, RD, ADShift) appear only where the handover asks for them.

## 1. Verdicts

| Milestone | Verdict | Why |
|---|---|---|
| **M3 (pilot, QR1/QR2)** | **NOT COMPLETE — BLOCKED** | Stages 1–4 are done. Stage 4 software checks: PASS. Stage 4 resource checks: BLOCKED. **Stage 5 is PENDING**: there is no written supervisor confirmation (D16) and no OSF registration (D19). **Stage 6 is NO-GO.** Real lighting: BLOCKED. Under D15, M3 can reach at most PARTIAL while real lighting is blocked |
| **M4 (handover scope)** | **INCOMPLETE — real data BLOCKED** | Code, unit tests and the synthetic end-to-end run PASS for B1–B3, B2m, T1–T4, B3-tol, QR3–QR6 and the API. The full synthetic P3 allocation study was **interrupted** on 30 December and completed on 1 January 2027 *(corr.)*. No real-data experiment of Milestone 4 ran. Ablations 1, 2 and 4 of the PDF are not in the study design *(corr.)*. The scientific parameters listed in [DECISIONS_PENDING.md](../../DECISIONS_PENDING.md) are open. The Docker image was not built. The Linux CI run of the new workflows was not done |

## 2. Milestone 3 (Phase B)

| Item | code | unit | synth e2e | resource | real | approval |
|---|---|---|---|---|---|---|
| Stage 3: pilot code (QR1 ρ, QR2 SCR, metrics, AU-PRO, bootstrap, manifests, leakage checks) | PASS | PASS (in the 349-test suite) | PASS (Stage 4 Run 2, chewinggum workload) | — | NOT RUN | delegated reviewer: rulings D1–D22, R1–R8, V1–V2; supervisor: **not in writing** |
| Stage 4: software checks | PASS | — | PASS | — | — | — |
| Stage 4: resource checks (D12 memory, R6 disk) | — | — | — | **BLOCKED** (D12: 5.65 GB needed, 4.36 GB available; R6: 7.08 GB needed, 3.47 GB free after Run 2, **1.54 GB free at 17:15 UTC**) | — | — |
| Capsules (D1) | — | — | NOT RUN (precondition not met) | BLOCKED | NOT RUN | not added under the D1 rule |
| Stage 5: supervisor confirmation (D16), OSF registration (D19) | — | — | — | — | — | **PENDING** — neither exists; none is claimed |
| Stage 6a–6c: mask encoding, crop check, visual preflight | code ready | PASS | — | — | **BLOCKED** (Stage 5) | — |
| Stage 6e: VisA pilot (4 objects, 5 seeds) | code ready | PASS | PASS (synthetic) | BLOCKED | **NOT RUN** | NO-GO |
| Real-lighting checkpoint (chunk08) | — | — | — | — | **BLOCKED** (no real-lighting data on this machine) | — |
| C1/C2 BatchNorm diagnostic | — | — | — | BLOCKED | NOT RUN | pretrained BN statistics stay the default |
| Pilot report | the Stage 4 report exists ([MILESTONE3_STAGE4_REPORT.md](MILESTONE3_STAGE4_REPORT.md)); the pilot results report is **NOT RUN** (no pilot) | | | | | |
| Pre-registration | **DRAFT, not registered** ([PREREGISTRATION_DRAFT.md](../../PREREGISTRATION_DRAFT.md)) | | | | | |

## 3. Milestone 4 (Phase C, handover scope)

| Item | code | unit | synth e2e | real | open decisions |
|---|---|---|---|---|---|
| B1: invariant bank, same budget, leave one family out | PASS | PASS | PASS (QR3) | NOT RUN | D-B1-shade, D-B1-ref |
| B2a / B2b / B2c | PASS | PASS | PASS (QR3, QR4, QR6, P3) | NOT RUN | D-B2-space, D-B2c-λ, D-B2b-src |
| B2m (exploratory "mixed") | PASS | PASS (w = 1 equals B2a; w required) | PASS (baselines) | NOT RUN | D-B2m-weight |
| B3: conformal threshold | PASS | PASS | PASS | NOT RUN | — (frozen P1, P2) |
| B3-tol: tolerance limit (P19) | PASS | PASS (refused below 29) | PASS (NOT RUN cells reported) | NOT RUN | — |
| B4 | interface only | PASS | — | **not trained** | — |
| T1: target-only bank | PASS | PASS | PASS | NOT RUN | D-T1-budget |
| T2: source bank + target patches | PASS | PASS (threshold re-scored) | PASS | NOT RUN | D-T2-mode |
| T3: grey-world / histogram matching | PASS | PASS | PASS | NOT RUN | — |
| T4: mean + 3 std | PASS | PASS | PASS | NOT RUN | D-T4-rule |
| P3 equal-budget rule across methods | PASS | PASS | PASS | — | D-QR3-equal-n |
| P3/P4 allocation study; P8 selection (dry run only) | PASS | PASS | 30 December: **INCOMPLETE** (full run interrupted; only a 102-record test passed). 1 January 2027: PASS, 4,590 records *(corr.)* | **NOT RUN** (VisA, P7) | D-P12-alloc |
| QR3–QR6 runners and tables | PASS | PASS | PASS | NOT RUN | D-QR4 |
| Reverse Distillation, ADShift (AUDIT M5) | NOT IMPLEMENTED (only the record format exists since 1 January 2027, [COMPARATORS.md](../../COMPARATORS.md)) | — | — | NOT RUN | D-COMP-family, D-COMP-adapt. v1 has simplified versions of two other comparators, outside the protocol *(corr.)* |
| PDF ablation 1 (layers) | PASS | PASS | 1 January 2027: PASS, 48 cells run, 0 NOT RUN *(corr.)* | NOT RUN | D-ABL-layers. v1 has a limited version on bottle, outside the protocol *(corr.)* |
| PDF ablations 2 (coreset sizes) and 4 (one B1 family at a time) | PASS | PASS | 1 January 2027: PASS, 96 cells and 65 cells run, 15 NOT RUN (P13) *(corr.)* | NOT RUN | D-ABL-coreset, D-ABL-B1-seen. v1 has limited versions on bottle, outside the protocol |
| API v2 (`/predict`, `/calibrate`, `/health`, `/metrics`, versions, rollback, drift) | PASS | PASS | PASS (demo, multi-server smoke test) | NOT RUN (mock model only) | D-API-alloc, D-α |
| Web interface (static, French) | PASS | `node --check` PASS | served by the demo | — | — |
| Docker / Compose | files written | `docker compose config` PASS | **image NOT BUILT** (not authorized) | — | — |
| CI workflows | written | YAML parses (actionlint not installed) | **NOT RUN on GitHub** (no push authorized) | — | — |
| Tracking (MLflow / local JSON) | PASS | PASS | PASS (local backend; MLflow not installed) | — | — |

## 4. Validation evidence of 30 December 2026

Every step ran under the benchmark-access audit hook (Python `sys.addaudithook`, loaded through `sitecustomize`).
The hook records every open, list or stat of the protected roots: the MVTec AD and VisA folders, `C:\datasets`,
and the forbidden copy. A step's audit is INVALID if a start record is missing or the log cannot be written.

| Step | Result | Audit |
|---|---|---|
| Stage 4 Run 2 (14:13–16:16 UTC) | exit 0; see the Stage 4 report | **not covered** (started before the hook) |
| Mutation check of the Stage 3 output guards (v2) | PASS | PASS, 0 events |
| Full suite before Phase C (16:26 UTC) | 321 tests, 318 pass, 3 skipped | PASS, 0 events |
| `decision_evidence.py` (16:25 UTC) | exit 0; E1–E6 now in DECISIONS_PENDING | PASS, 0 events |
| `demo_synthetic.py` | PASS (17 s) | PASS, 0 events |
| `smoke_multiworker.py`, `workers` topology | 5 of 6 runs PASS; 1 failed on a uvicorn/Windows start-up race (WinError 10022). The first run, with the old script, hung and failed for the same reason | PASS, 0 events |
| `smoke_multiworker.py`, `processes` topology | PASS | PASS, 0 events |
| Full suite after Phase C (16:58–17:02 UTC) | **349 tests, 346 pass, 0 fail, 3 skipped**; worktree verify PASS | PASS, 0 events, 5 start records |
| Synthetic study, all groups (`next_study.py --qr all --seeds 0 1 2 --draws 3`) | **INCOMPLETE** *(corr.)*: QR3, QR4, QR5, QR6 and baselines written; the run stopped during the allocation study, with no exit record | 0 events in the part that ran; the audit cannot be closed without an exit record |

The audit logs, outputs and tool copies are archived outside the repository in
`%USERPROFILE%\lightshift-ref\stage4_run2_2026-12-30\` (`validation_window\`, and `phase_c\` for the 349-test suite
**only**). The study, demo and server-test logs after 16:42 UTC were archived on 1 January 2027 *(corr.)*; see
[EVIDENCE_ARCHIVE.md](EVIDENCE_ARCHIVE.md).

## 5. Actions that need an authorization or a person

| # | Action | Who | Unblocks |
|---|---|---|---|
| 1 | Dated written confirmation of S1–S5 and of the delegation S6 (D16) | supervisor | Stage 5 → Stage 6 |
| 2 | OSF registration of Part A of [PREREGISTRATION_DRAFT.md](../../PREREGISTRATION_DRAFT.md), with the commit hash of the analysis code (D19) | user | Stage 6 |
| 3 | Commit (and, separately, push) of this working tree on `milestone-3-pilot` | user | item 2 (the registration needs a commit); Linux CI run |
| 4 | Free memory (commit available ≥ 5.65 GB, D12) and disk (≥ 7.08 GB free on the output volume, R6), or name another output volume | user | Stage 6d/6e |
| 5 | Step-by-step authorization of Stage 6a–6e (real VisA access, one step at a time) | user, after 1–2 | QR1/QR2 on real data |
| 6 | Freeze of the open decisions in [DECISIONS_PENDING.md](../../DECISIONS_PENDING.md) (the delegated reviewer, and the supervisor where required) | reviewer / supervisor | QR3–QR6 and the baselines on real data |
| 7 | VisA selection run (P7, P8) → `configs/visa_selection.json` (P21) | user authorization | P12 main comparison |
| 8 | M2AD on a non-C: volume (download and licence) | user | the main study; real lighting |
| 9 | Docker image build (pulls base images and the CPU torch wheel) | user | deployment check |
| 10 | The supervisor's **written** reading of the screw ± 1 question (Milestone 2). Internal rule (± 2 each, ± 1 mean): PASS. PDF rule (± 1 each): not met. Written approval: NOT VERIFIED *(corr.)* | supervisor | the M2 record |

## 6. Changed files in this session (uncommitted)

Created:
- **Code:** `src/lightshift/methods/baselines.py`
- **Tests:** `tests/test_methods_baselines.py` (28 tests)
- **Documents:** `docs/MILESTONE3_STAGE4_REPORT.md`, `docs/PREREGISTRATION_DRAFT.md`, `docs/REPORT_INTERIM.md`,
  `docs/MILESTONE3_4_STATUS.md`

Changed (all of these were already untracked from earlier sessions, except `REPRODUIRE.md` and
`VERIFICATION.md`, which are tracked):
- **Methods:** `src/lightshift/methods/alignment.py` (B2m), `pipeline.py` (corrections, threshold rules,
  T1–T4, B3-tol)
- **Study:** `src/lightshift/study/design.py` (P3 allocation, baselines, P3 cells), `runner.py`, `schemas.py`,
  `tables.py` (P8 dry run)
- **Service:** `src/lightshift/service/store.py` (Windows retry)
- **Scripts and experiments:** `experiments/next_study.py`, `scripts/smoke_multiworker.py` (rewrite)
- **Configuration:** `configs/study_next.toml` (draft)
- **Tests:** `tests/test_service_api_v2.py` (retry tests), `tests/test_integration_delivery.py` (import-closure test)
- **Documents:** `docs/DECISIONS_PENDING.md` (E1–E6 filled, new decisions), `docs/ENGINEERING_GUIDE.md`,
  `docs/REPRODUIRE.md` (new section only), `docs/VERIFICATION.md` (new section only)

Not changed:
- the frozen protocols;
- plan revision 7;
- `results/`;
- the committed history;
- `main`.

No dataset was read, downloaded or listed during the audited window. Before that window, earlier on
30 December, the folder names under `C:\datasets` were listed once (metadata only; disclosed in the Stage 4
report §5).

## 7. Corrections of 1 January 2027

| Where | First version | Correction |
|---|---|---|
| §1, §3, allocation study | synthetic run PASS | the full run was interrupted; only a 102-record command-line test had passed. Completed on 1 January 2027 |
| §3 | ablations 1, 2 and 4 not mentioned | they are missing from the study design |
| §3, comparators | NOT RUN | NOT IMPLEMENTED; v1 has simplified versions of two others |
| §4, study row | pointed to a row of VERIFICATION.md that did not exist | the row exists now |
| §4, archive | all logs after 16:42 UTC archived | only the 349-test suite was |
| §5, item 10 | approval question | both verdicts and the missing written approval are stated |

Resource readings in §2 are those of 30 December. Later readings are higher, but no resource gate of the real pilot has
been run since.
