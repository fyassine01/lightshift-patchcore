# Milestone 3 pilot: implementation notes (Stage 3)

Developer notes for the code in `src/lightshift/pilot/`. They record how the approved plan
(`docs/MILESTONE3_PILOT_PLAN.md`, revision 7, commit `85a41e4`) is implemented, and the implementation
decisions taken by the delegated reviewer when assessing the Stage 3 report. These are the delegated reviewer's
decisions, relayed by the user. The supervisor has not confirmed them in writing. They do not change the
plan, the frozen protocol or any Milestone 2 result.

No benchmark data was read to write or test this code. All tests use synthetic images, masks, arrays and
temporary directories.

## A. AU-PRO bootstrap (D4, D7)

- The QR1 secondary outcome is the AU-PRO drop at FPR 0.30. It is analysed like the primary outcome and gets its own conclusion. It is never merged into the AUROC verdict.
- The point estimate uses the exact `metrics.au_pro` values in `metrics.csv`.
- The interval uses a paired image-level bootstrap. The test-image draw for each resample is the same one used for AUROC, every condition and every seed. A drawn image brings its mask, its maps and its scores together.
- Per-image counts make this affordable (`pilot/au_pro.py`, file `au_pro_counts.npz`, outside Git):
  - for each image, its normal pixels at or above each threshold of a fixed grid;
  - for each 8-connected region, its pixels at or above each threshold.
- A resample weights these counts by image multiplicity. Every grid threshold is a real pixel score, so each grid point is an exact point of the resample's own curve. The only approximation is the trapezoid between grid points, which are spaced 0.0005 apart in point FPR. Tests keep the difference from `metrics.au_pro` below 2 × 10⁻³; it is about 10⁻⁴ in practice. The run reports the largest difference.
- A replicate is invalid when any AU-PRO value it needs is undefined, for example when no defective image is drawn, or when the curve does not reach FPR 0.30 on the grid (the grid extends to point FPR 0.50). Valid and invalid counts are reported, and the interval is labelled "conditional" when any replicate is excluded (as under R7). An invalid replicate is never filled with zero.
- No inferential AU-PRO verdict is issued without an interval. The point estimate is then reported as descriptive only, with `verdict: null`.
- Perspective has no AU-PRO.

## B. Channel-drift sufficient statistics (D6, V2)

- Drift observations are spatial positions of the raw layer2 and layer3 maps, plus the supplementary embedding. The bootstrap resampling unit is the image (D4).
- For every image, layer and channel, the files keep three numbers: a float64 sum, a float64 sum of squares, and the spatial-position count. They are stored outside Git in `pool_channel_sums.npz` and `train_channel_sums.npz`, with the position count stored per image.
- `features.reconstruct` turns them into the position mean and the population standard deviation of any weighted set of images.
- Git keeps only the aggregates μs, σs and μt per object, seed, layer, channel and condition, with their position and image counts (`drift_statistics.npz`).
- In a resample, each image's statistics enter with its multiplicity, so all of an image's positions move together. Positions are never resampled on their own.

## C. Mandatory CI

- `verify.yml` installs `requirements-test.txt` (`PyYAML==6.0.5`, a declared test dependency; a test asserts the exact pin and the installed version).
- `scripts/check_worktree.py` records the working tree before the tests. After the tests, `git diff --exit-code` runs, and `check_worktree.py verify --strict` fails on any of:
  - a tracked change;
  - a new untracked file;
  - a new git-ignored file, such as anything under `outputs/`.
- Python bytecode caches are the only exception.
- The structural YAML tests import PyYAML unconditionally, so they run rather than skip.

## D. Legacy workflow

- `scripts/compare_legacy_outputs.py` exits 1 on any mismatch: a differing, missing or non-regenerated CSV.
- `--allow-mismatch` is a local diagnostic override only. The manual workflow `legacy-reporting.yml` has no input and never passes that flag, so any mismatch fails the run.

## E. Implementation choices

| Topic | Decision | Where |
|---|---|---|
| Contrast ring | An 8-pixel-wide exterior band around the defect mask on the canonical 224 × 224 grid: pixels outside the mask within Euclidean distance 8 of it. Descriptive evidence for the visual pre-flight only, never a scoring criterion. | `preflight.contrast_ring`, `contrast_ratio` |
| Seeds and backbone | One fixed backbone is shared by every seed. The run seed controls the split and the coreset only. Synthetic runs use a fixed shared backbone with random weights. Real runs use the identical frozen pretrained checkpoint for every seed and object, identified by the checkpoint file SHA-256 (`patchcore.WEIGHTS_SHA256`, checked by `verify_weights`) and by a SHA-256 of the loaded tensors. That tensor hash is checked after every seed, so the backbone must stay frozen. | `runner.state_sha256`, `runner._check_backbone` |
| Authorization record | One strict JSON record per step, holding: schema version; dataset; plan revision and commit; the exact authorized step; the supervisor confirmation reference and its SHA-256; the OSF registration reference, version and timestamp; and the user's explicit authorization for that step. Genuine records are stored outside the repository, in the directory named by the environment variable `LIGHTSHIFT_M3_AUTH_DIR`, as `step_<step>.json` (Stage 4 adjustment 2). The variable must be an absolute path. The directory is resolved, following symlinks and junctions, and refused if it resolves inside the repository. A record file that is a symlink is also refused. Access fails closed when the variable, the directory or a valid record is missing. There is no default location and no per-call override. Missing or invalid evidence blocks access. No genuine record exists, and none was created. | `pilot/access.py` |
| Git artifact limit | 10 MiB per individual tracked artifact. A required artifact over the limit raises `ReviewerApprovalRequired`: the run stops for the reviewer's approval, nothing is written, and nothing is silently moved outside Git. | `pilot/artifacts.py` |
| 1000 × 1000 | One standardized synthetic workload for Stage 4 only, not a maximum benchmark image size. In Stage 6, step 6b records each object's actual image dimensions. The 6d resource gate blocks an object whose largest image has more pixels than the measured workload (`resources.dimension_gate`). | `experiments/m3_synthetic_resource_test.py`, `pilot/resources.py`, `experiments/m3_run_pilot.py` |

## Stage 4 tooling (synthetic only)

| Script | Purpose | Output (not Git) |
|---|---|---|
| `experiments/m3_aupro_validation.py` | Compares the accelerated AU-PRO bootstrap with exact `metrics.au_pro` on duplicated images. Eight synthetic 224 × 224 cases cover smooth maps, the PatchCore map pipeline, 16-level and 3-level ties, imbalanced regions, rare defects (invalid replicates), a weak signal and strong separation. Criterion: absolute error ≤ 0.002, and identical validity. | `outputs/milestone3/stage4/aupro_validation.json` |
| `experiments/m3_bootstrap_timing.py` | Runs the full analysis, AU-PRO bootstrap included, at 10,000 resamples on synthetic arrays of the pilot's real sizes. It records the time and the process memory peaks. Synthetic verdicts are discarded. | `outputs/milestone3/stage4/bootstrap_timing.json` |
| `experiments/m3_synthetic_resource_test.py` | Measures the WRN50 random-weights run at the 1000 × 1000 workload, capsules first and then chewinggum. Before each object it checks the plan's precondition: commit available must reach about 4.2 GB for a core object and 5.3 GB for capsules (plan estimates). If not, the object is recorded as **BLOCKED — resource constraints** and not started. The summary also gives output sizes computed from array shapes and the R6 disk rule against current free space. | `outputs/milestone3/stage4/stage4_summary.json` |
