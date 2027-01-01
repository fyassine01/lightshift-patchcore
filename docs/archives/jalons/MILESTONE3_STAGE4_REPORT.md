# Milestone 3, Stage 4: synthetic software and resource checks (report)

Date: 30 December 2026. Branch `milestone-3-pilot`, HEAD `85a41e4` (plan revision 7, SHA-256
`5c6416dfb5bc94770159c2c8bf22b87e719846762e5bdb99079ca18846a11dda`, unchanged), working tree **not committed**.
Everything here uses synthetic images or arrays generated in memory and random backbone weights. No VisA,
MVTec AD, MVTec AD 2 or M2AD image, mask, CSV or annotation was read. No number in this report is a
scientific result: synthetic scores are meaningless and were discarded.

Statuses: PASS, FAIL, BLOCKED, NOT RUN, INCOMPLETE (plan §0).

## 1. Summary

| Check | Status | Evidence |
|---|---|---|
| AU-PRO bootstrap acceleration vs exact `metrics.au_pro` | **PASS** | 8 synthetic cases, largest error 2.97 × 10⁻⁴ (criterion ≤ 2 × 10⁻³), identical validity |
| Analysis with the AU-PRO bootstrap at 10,000 resamples | **PASS** (software) | 1,549 s, 154.9 s per 1,000 resamples; peak committed 2.40 GB; D12 for that process PASS |
| WRN50 pilot code path, chewinggum workload | **PASS** (software) | Run 2: exit 0, 5 seeds, 11,561 forward passes, 7,346 s |
| WRN50 pilot code path, capsules workload | **BLOCKED — resource constraints** | precondition not met in Run 1 and Run 2; never started, never measured |
| D12 memory rule for a real run, machine state of 30 December | **BLOCKED — resource constraints** | needs 5.65 GB commit available; 4.36 GB measured |
| R6 disk rule, output volume C: | **BLOCKED — resource constraints** | needs 7.08 GB (core) / 7.54 GB (with capsules) free; 3.47 GB free after Run 2 |
| Capsules decision (D1) | capsules **not added** under the D1 rule | D1: added only if a resource check passes before any outcome; it did not run |

Stage 4 software checks: **PASS**. Stage 4 resource checks: **BLOCKED — resource constraints**. The
workload, the seeds, the objects and the resource criteria were not changed to obtain a PASS (D12).

## 2. Stage 4 Run 2 (WRN50, random weights, synthetic images)

- Command (default workload, launched by the previous session in the background):
  `.venv/Scripts/python.exe experiments/m3_synthetic_resource_test.py`. Objects capsules then chewinggum;
  synthetic originals of 1000 × 1000 pixels (one standardized synthetic workload, not a benchmark image
  size); seeds 0–4; group sizes from `configs/datasets.toml` (chewinggum: 453 train, 50 + 100 test).
- Start 2026-12-30T14:13:26Z, end 2026-12-30T16:16:17Z (2 h 02 min 51 s), exit code 0.
- Identity: no formal run ID. Background shell `bcm80d5vv`; run name `milestone3-pilot/synthetic/chewinggum`. Code:
  HEAD `85a41e4` with uncommitted changes, so no commit identifies the exact code.
- Run 2 started **before** the benchmark-access audit window. It is not covered by the audit hook (§5).
  Its code path is `runner.SyntheticDataset`, which generates images in memory.

| Object | Precondition (commit available ≥ plan estimate) | Run |
|---|---|---|
| capsules | 4.36 GB < 5.30 GB: **BLOCKED — resource constraints** | not started |
| chewinggum | 4.36 GB ≥ 4.20 GB: PASS | **PASS**, exit 0 |

Chewinggum measurements (process peaks of the worker, `stage4_summary.json`):

| Measure | Value |
|---|---|
| Peak working set | 2.89 GB (2,894,094,336 B) |
| Peak committed | **4.52 GB** (4,522,172,416 B); plan estimate ≈ 4.2 GB, exceeded by 7.7 % |
| Forward passes | 11,561 (pool union 283 images) |
| Time | train sums 190 s, pool sums 2,409 s, banks 1,558 s, test scoring 2,300 s, metrics 885 s; total 7,346 s |
| Time per forward pass, overall | 0.635 s (CPU, Ryzen 5 PRO 5650U, 6 cores / 12 threads) |
| Outputs written | 385.5 MB under `outputs/milestone3/stage4/chewinggum/` (bulky 381.4 MB) |
| D12 rule at the end (1.25 × peak committed) | required 5.65 GB, available 4.36 GB: **BLOCKED** |

Projection (an estimate, not a measurement): the four core objects have similar group sizes, so the real
pilot would take about 4 × 7,346 s ≈ 8.2 h of sequential CPU time, plus capsules if it is added.

Resource samples every 2 minutes (worker CPU, private memory, working set, system commit, free memory) were
recorded by a read-only sampler from 14:48Z to the exit. During the run the system came close to its commit
limit: free commit fell to 1.03 GB and free physical memory to 0.77 GB. Windows enlarged the page file
(allocated 15.6 GB, setting 8–16 GB; the commit limit rose from 25.5 GB to 30.1 GB).

**Disk.** Free space on C: fell from 12.85 GB (before the chewinggum worker) to 3.47 GB (after it), while
the run wrote 0.39 GB. About 5 GB is the page-file growth; the remaining ≈ 4.4 GB was not attributed and
was not caused by the run's output folder. Nothing was deleted. A page file usually returns to its initial
size only after a reboot.

## 3. Earlier Stage 4 checks (same day, synthetic)

- AU-PRO validation (`experiments/m3_aupro_validation.py`): PASS on all 8 cases (smooth, PatchCore map
  pipeline, 16-level and 3-level ties, imbalanced regions, rare defects with 33 invalid replicates of 101
  and no validity mismatch, weak signal, strong separation). Largest absolute error 2.97 × 10⁻⁴.
- Bootstrap timing (`experiments/m3_bootstrap_timing.py`): 5 objects, 22 conditions, 5 seeds, 10,000
  resamples. Setup 354.9 s, analysis 1,549.2 s. Peak working set 1.62 GB, peak committed 2.40 GB. D12 for
  that process: required 3.00 GB, available 3.81 GB, PASS. AU-PRO interval computed.
- Run 1 of the resource harness: capsules BLOCKED (4.15 < 5.3 GB), chewinggum BLOCKED (4.15 < 4.2 GB);
  R6 BLOCKED (5.44 GB free). Kept as `stage4_summary_run1_2026-12-30.json`.

## 4. Validation window after Run 2 (30 December 2026, 16:18–16:42Z)

Each step ran under the benchmark-access audit hook (§5), with its own log, complete output and exit code.

| Step | Command | Exit | Result |
|---|---|---|---|
| 1 | Stage 3 mutation check, v1 (hand-coded expected side effects) | 1 | the oracle was wrong for one case (below) |
| 2 | Stage 3 mutation check, v2 (side effect measured per mutant) | 0 | **PASS** |
| 3 | targeted tests of the untested changes (124 tests) | 1 | 1 failure, 1 error: two genuine defects (§6) |
| 4 | the two affected modules after the fixes (28 tests) | 0 | PASS |
| 5 | concurrency test repeated 15 times | 0 | 15 / 15 PASS |
| 6 | `experiments/decision_evidence.py` | 0 | E1–E6 written (synthetic evidence, decides nothing) |
| 7 | full suite between `check_worktree.py snapshot` and `verify` | 0 | **321 tests, 318 passed, 0 failed, 0 errors, 3 skipped**; worktree verify PASS |
| 8 | `scripts/demo_synthetic.py` | 0 | PASS (17 s) |
| 9 | `scripts/smoke_multiworker.py` (original script) | 1 | FAIL after a 10-minute hang (§6) |
| 10–12 | smoke test after the fix: `workers` topology × 6, `processes` topology × 1 | — | `workers` 5 / 6 PASS, `processes` PASS (§6) |
| — | workflow YAML parse, `node --check app/static/v2/app.js`, `docker compose config` | 0 | PASS; Compose refuses to start without `LIGHTSHIFT_API_TOKEN`; nothing built or pulled |

The 3 skipped tests: the MVTec integration fixture, the reference-code equivalence (needs the authors'
clone and faiss), and the file-symlink refusal (needs a Windows privilege; runs on the Linux CI).

**Mutation check.** The rewritten Stage 3 refusal test (`tests/test_m3_core.py`,
`test_paths_inside_the_repository_are_refused`) was compared with the accepted original on fake
repository roots, with mutants of `access._refuse` that leave a side effect before refusing. v1 expected a
side effect for "mkdir outputs/milestone3" when that folder already exists; `mkdir(exist_ok=True)` changes
nothing there, so the rewritten test correctly passes. v2 measures each mutant's effect on its own (names
and SHA-256 of every entry before and after). Result: the rewritten test gives the original's result in
every case where `outputs/milestone3` is absent, fails on every measured side effect and passes when there
is none. The original fails whenever `outputs/milestone3` exists, even without a mutant: it depended on the
machine state. The protection is therefore not weakened.

## 5. Benchmark-access audit

Three levels, kept apart:

1. **Audit infrastructure self-test: PASS.** A Python `sitecustomize` hook, loaded through `PYTHONPATH` by
   every Python process of a step and inherited by its children, records `open`, `os.listdir`,
   `os.scandir`, `glob.glob`, `os.stat`, `os.lstat` and `os.path.exists / isfile / isdir / islink` under the
   protected roots. On a temporary synthetic protected root all 9 required event types were recorded, and
   the unprotected control path was not.
2. **Audit of the validation window: PASS** for every step of §4. All logs were readable, there was no
   write-failure file, and each step had at least one start record. The start records match the expected
   processes: test runner and subprocesses, uvicorn supervisor and workers. **0 protected-path events.**
   Protected roots: the configured MVTec AD and VisA default roots, `C:\datasets`, and the forbidden
   other-project MVTec copy. No `MVTEC_AD_ROOT`, `VISA_ROOT` or `M2AD_ROOT` override was set, and M2AD has
   no default root.
3. **Independent OS-level monitoring: NOT RUN.** The hook does not see native code that opens files
   itself, `os.DirEntry.stat()`, functions bound before the hook loaded, or non-Python processes. It does
   not prove that no access was possible.

Disclosures:
- Earlier the same day, before the audit window, folder names under `C:\datasets` and
  `C:\datasets\LightShift-PatchCore` were listed. That is directory metadata only; no file inside was
  opened according to the previous session's report.
- Stage 4 Run 2 ran before the audit window and is not covered.
- Tooling fix (scratchpad only): the writability precheck appended to the same probe log at every call, so
  a second call saw 2 start records and refused to run (correctly, fail-closed). It now clears its own
  probe first and still requires exactly one start record.

## 6. Defects found and fixed (uncommitted)

| Defect | Evidence | Fix | Verification |
|---|---|---|---|
| `CalibrationStore.activate` fails on Windows when activations or reads overlap: `os.replace` → `PermissionError [WinError 5]` | `test_concurrent_calibrations_and_predictions` ERROR, first run | bounded retry (100 × 10 ms) around `os.replace` and around reads of the active pointer; a permanent error still surfaces | 2 new deterministic tests (transient error retried; permanent error raised, no "activated" event); concurrency test 15 / 15 |
| The image-dependency test counted optional imports as requirements (`tqdm` via torch.hub, `sniffio` via anyio, `charset_normalizer` via numpy.f2py, `psutil` via joblib) | `test_api_import_closure_is_declared_for_the_image` FAIL | the test re-imports the API with every undeclared module blocked and must succeed; only those four are tolerated; negative control: blocking numpy must fail | PASS |
| `smoke_multiworker.py` hung forever on Windows: it killed only the venv launcher, and `communicate()` without a timeout waited on a stderr pipe still held by an orphaned worker | 610 s step, one orphaned uvicorn worker | server output to files; whole process tree stopped (`taskkill /T` on Windows, process group on POSIX); new `--topology processes` | no hang in 7 runs, no leftover process |

**Multi-worker on Windows.** With uvicorn 0.27.1, `--workers 2` intermittently loses one worker at startup:
when both start at the same moment, one fails with `OSError [WinError 10022]` in `sock.listen`. On this
machine, 2 of 7 `workers` runs saw only one worker, and the test correctly reported FAIL each time. That
is a uvicorn socket-sharing race on Windows, not a store defect. The `processes` topology (independent
servers sharing one store directory, the property the design relies on) passed. The Linux deployment
target (Docker, `synthetic-demo` workflow) was **not run**: the workflow is not pushed, and no image was
built (disk).

## 7. What blocks the next stages

- **Stage 5: PENDING.** The supervisor's written confirmation (D16) and the OSF registration (D19) are
  actions of the supervisor and the user. Neither exists.
- **Stage 6: NO-GO.** Stage 5 is incomplete. Separately, on this machine as it is today:
  - the D12 memory gate is BLOCKED (5.65 GB of commit needed, 4.36 GB available);
  - the R6 disk gate is BLOCKED (7.08 GB free needed, 3.47 GB available).

  Freeing memory (closing programs) and disk space is the user's decision. Reducing the workload is not
  allowed.
- **Capsules:** not added (D1). A new synthetic check that passes before the freeze would be needed to
  add it.

## 8. Evidence locations (outside Git)

- `outputs/milestone3/stage4/`: harness outputs, with SHA-256 listed in the archive manifest.
- `%USERPROFILE%\lightshift-ref\stage4_run2_2026-12-30\`: Run 2 log, launch command, sampler scripts and
  CSVs, summary, compact outputs, and SHA-256 manifests.
- Per-step audit logs and outputs of §4: the same folder, `validation_window\`.
- Run 1, AU-PRO validation and bootstrap timing console logs: archived on 1 January 2027 in
  `%USERPROFILE%\lightshift-ref\evidence_2027-01-01\m3_stages3_4_2026-12-30\` ([EVIDENCE_ARCHIVE.md](EVIDENCE_ARCHIVE.md)).
