# Next steps: MVTec AD and the PatchCore reproduction gate

**Update, 29 December 2026: done.** MVTec AD is installed and verified (FULL_PASS), and the gate gave PASS under the frozen rule at `9a32bee`; see [MILESTONE2_FINAL_REPORT.md](MILESTONE2_FINAL_REPORT.md). This handover is kept as the procedure that was followed.

State on 29 December 2026, branch `milestone-2-prep` (commit `d5bcc27`). The software for milestone 2 is ready and tested (CI passed). The gate itself is **NOT RUN**, because MVTec AD is not installed. **Milestone 2 is not complete** until the gate gives PASS for screw, pill and capsule.

## 1. Install MVTec AD (team, by hand)

1. A team member accepts the MVTec AD licence (CC BY-NC-SA 4.0) on the MVTec website and downloads the dataset. Nobody else may accept it for them.
2. Extract it so that the category folders sit directly under this folder:

   ```
   C:\datasets\LightShift-PatchCore\MVTec-AD\
       screw\train\good\*.png
       screw\test\good\*.png  screw\test\<defect>\*.png
       screw\ground_truth\<defect>\*_mask.png
       pill\...   capsule\...   (and the 12 other categories)
   ```

   If the archive unpacks into an extra folder level, move the category folders up one level.
3. Keep the data outside Git and out of any Docker image: the licence is non-commercial and share-alike.
4. Do not use any other copy, for example the partial copy in `hrimech_project` (it has only bottle, carpet and hazelnut).

If the data has to go somewhere else, set `MVTEC_AD_ROOT` to that folder, or pass `--root` to both commands below.

## 2. Verify the dataset

Run this in PowerShell from the repository root:

```powershell
.venv\Scripts\python experiments\verify_datasets.py mvtec_ad --out results\datasets\mvtec_ad_check.json
```

| Status | Meaning | Gate allowed? |
|---|---|---|
| FULL_PASS | all 15 categories are valid, and the totals equal the paper's (5,354 images, 1,725 in the test set) | yes |
| GATE_PASS | screw, pill and capsule are each valid; other categories are missing | yes |
| PARTIAL | the categories present are valid, but at least one of screw, pill or capsule is missing | no |
| FAIL | something is corrupt or inconsistent: a missing mask, an empty folder, a category with no defect type, or totals that differ from the paper's | no; fix the copy first |
| NOT RUN | the folder does not exist or has no category in it | no |

The report lists `gate_categories` (valid / MISSING / invalid) and every problem found. The script exits with code 1 only on FAIL.

## 3. Run the reproduction gate (only after explicit authorization)

The working tree must be clean, so that the recorded commit describes the code that ran. Then:

```powershell
.venv\Scripts\python experiments\reproduce_patchcore.py
```

This runs screw, pill and capsule one after another, each in its own process, on the CPU. Seed 0, with the authors' settings from `configs/reproduction.toml`: WideResNet50 layers 2 and 3, 1 % coreset, k = 1. Nothing is passed on the command line, so nothing can drift from the frozen configuration. If the dataset is not FULL_PASS or GATE_PASS, the runner refuses: every category is NOT RUN and the reason is written to `gate.json`. The runner checks the SHA-256 of the pretrained weights before it starts. The runtime and peak RAM on this machine have not been measured yet; the run records both.

Do not pass `--random-weights` (it is for tests only and never gives a verdict) or `--allow-dirty` for the real run.

## 4. Outputs

| File | Content |
|---|---|
| `results/reproduction/<category>/scores.csv` | raw image scores, with image ID and label, and no threshold |
| `results/reproduction/<category>/record.json` | commit, configuration and its hash, seed, image IDs, library versions, hardware, runtimes, peak RAM, memory-bank size, metrics |
| `results/reproduction/gate.json` | dataset readiness, per-category metrics and status, and the overall verdict |

The run overwrites the current `gate.json` (NOT RUN). The old version stays in Git history. Commit the new outputs as they are, whatever the verdict.

## 5. Acceptance criteria

Image AUROC (%), computed by our own code. Targets come from the paper (arXiv 2106.08265v2, Table S1, row PatchCore-1):

| Category | Target | Allowed range (± 2 points) |
|---|---|---|
| screw | 96.4 | 94.4 – 98.4 |
| pill | 97.0 | 95.0 – 99.0 |
| capsule | 98.0 | 96.0 – 100.0 |
| mean of the three | 97.13 | 96.13 – 98.13 (± 1 point) |

Both conditions must hold: each category within ± 2 points, **and** the mean within ± 1 point. Pixel AUROC and AU-PRO@0.30 are also saved. The paper's values (Tables S2 and S3) are in `configs/reproduction.toml` for comparison, but they do not decide the gate.

## 6. Reading the verdict

- **PASS**: all three categories were measured with the pretrained weights, each is within ± 2 points and the mean is within ± 1 point. Milestone 2 can then be proposed for review. Competing methods stay blocked until that review approves it.
- **FAIL**: all three were measured, but at least one category is off by more than 2 points, or the mean is off by more than 1 point. A category row can read PASS while the overall verdict is FAIL, because of the mean. Do not change the settings, the seed or the targets to make it pass. Report the numbers as they are, then look for the cause: data layout, weights hash, or a comparison with the reference code (`experiments/check_patchcore_reference.py`).
- **NOT RUN**: no verdict. The cause is one of: the dataset was not ready, a worker crashed (the end of its error output is stored in `gate.json`), or random weights were used. A NOT RUN is never counted as a pass or a fail.

## 7. Still blocked after the gate

Milestone 3, the methods B1–B3 and T1–T4, the competing methods, and every M2AD experiment. The M2AD experiments also need the frozen VisA selection (PROTOCOL.md §7, rule M11).
