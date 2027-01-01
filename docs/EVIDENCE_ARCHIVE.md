# Evidence archive and backup

Nothing here is in Git. Everything is on **one physical disk** (C:), so it does not protect against a disk failure. Copy the
two parent folders, `lightshift-backup` and `lightshift-ref`, to another device.

| Folder under `%USERPROFILE%\` | Content |
|---|---|
| `lightshift-backup\2027-01-01_phase1_pre\` | Backup taken **before** phase 1: every branch (git bundle), the 74 changed files, synthetic Stage 4 outputs. Restore steps in `RESTORE.md`, restore proof in `RESTORE_TEST.txt` |
| `lightshift-backup\2027-01-01_phase1_post\` | Same, **after** phase 1; also the state **before** task S1 |
| `lightshift-backup\2027-01-01_s1_post\` | Same, **after** task S1; also the state **before** task S2 |
| `lightshift-backup\2027-01-01_s2_post\` | Same, **after** task S2; also the state **before** task S3 |
| `lightshift-backup\2027-01-01_s3_post\` | Same, **after** task S3 |
| `lightshift-ref\stage4_run2_2026-12-30\` | Stage 4 Run 2 and the audited steps of 30 December (existing archive, unchanged) |
| `lightshift-ref\diagnostic_originals\` | Screw and BatchNorm diagnostics (existing archive, unchanged) |
| `lightshift-ref\evidence_2027-01-01\` | Everything that was still only in temporary folders at the end of phase 1 |
| `lightshift-ref\s1_2027-01-01\` | Task S1: records of both ablations, regression reruns, gate records, audit logs, test logs, scripts. Checked with `SHA256SUMS.txt`. Synthetic |
| `lightshift-ref\s2_2027-01-01\` | Task S2: same content for the layer ablation, plus the WRN50 memory measurement. Synthetic |
| `lightshift-ref\s4_2027-01-01\` | Task S4: copies of the files it created or changed, test logs, access logs, checks on deliberate defects. Synthetic |
| `lightshift-ref\s3_2027-01-01\` | Task S3: same content for the secondary metrics, with and without the option. Synthetic |

## Content of `evidence_2027-01-01`

`INVENTORY.csv` gives, for each file: archive path, original path, size, date, SHA-256, experiment identity and kind of
data. `SHA256SUMS.txt` can be checked with `sha256sum -c`. 677 files, 57 MB,
all verified after the copy; no file reported missing. Originals were left in place.

| Folder | Experiment or step | Configuration |
|---|---|---|
| `m1_2026-12-29` | Milestone 1 scratch checks | v1 and v2 metrics compared; reversed conformal formula caught |
| `m2_gate_and_screw_2026-12-29` | Logs of the **real** MVTec AD gate and screw diagnostic | Commits `9a32bee` and `95621c1`, seed 0. Text logs only, no image |
| `m3_stages3_4_2026-12-30` | Stage 3 test suites; Stage 4 **Run 1**, AU-PRO validation and bootstrap timing logs; Run 2 evidence as first collected; a reduced study | HEAD `85a41e4`, dirty tree. Synthetic |
| `phase_c_2026-12-30` | Audited steps 21 to 23, demos, server-test stores, **interrupted** full study | `next_study.py --qr all --seeds 0 1 2 --draws 3`. Synthetic |
| `reconciliation_2027-01-01` | 349-test rerun of 10:22Z and tree hashes | Uncommitted tree |
| `phase1_2027-01-01` | Allocation study, QR4 study, gate records, audit logs, final test run | Seeds 0–2 with 3 draws; seeds 0–4 with 20 draws. Synthetic |

## Missing or not recoverable

| Item | Reason |
|---|---|
| Exit record, `records_p3.jsonl` and `raw_scores.json` of the 30 December full study | Never written: the run stopped during the allocation study |
| Resource samples of Run 2 before 14:48Z | The sampler started 35 minutes after the run |
| Access-audit logs of Run 1, Run 2, AU-PRO validation and bootstrap timing | They ran before the audit hook existed |
| The exact code version of Run 2 | The tree was uncommitted; only HEAD `85a41e4` and "dirty" are recorded |
| Per-test logs of the GitHub runs | They need a GitHub login |

## Left in place on purpose

| Item | Reason |
|---|---|
| `outputs/compact/` (v1 feature caches) | Derived from real MVTec images. Contents not read or copied. **They have no second copy** |
| File listing of the MVTec AD archive, VisA split CSV, M2AD metadata (temporary folders) | Benchmark files; they can be downloaded again |
| Large synthetic arrays of Stage 4 (381 MB) | Already in the backup |
