# Milestone 2 handover: PatchCore reproduction gate

For the teacher's review. Branch `milestone-2-prep`, 29 December 2026. Nothing is merged into `main` (`733f2c4`).

## 1. Status

- **Frozen gate: PASS.** The project review accepted it on 29 December 2026.
- **One open point for you:** which tolerance applies (§3). Under the subject's ± 1 point per category, screw is outside by 0.09.
- **Milestone 3 has not started** and will not start before you have reviewed that point.

## 2. Results

Vanilla PatchCore with the authors' settings: WideResNet-50 layer2 + layer3, 1 % coreset, k = 1, seed 0. ImageNet weights, SHA-256 checked. The run used the CPU, at commit `9a32bee` with a clean working tree. Image AUROC in %:

| Category | Paper (Table S1, PatchCore-1) | Measured | Gap | Frozen rule (± 2) | Subject PDF (± 1) |
|---|---:|---:|---:|---|---|
| screw | 96.4 | 95.3064 | −1.0936 | PASS | **outside by 0.09** |
| pill | 97.0 | 97.4086 | +0.4086 | PASS | within |
| capsule | 98.0 | 97.6865 | −0.3135 | PASS | within |
| mean | 97.1333 | 96.8005 | −0.3328 | PASS (± 1) | — |

Recomputing the AUROC from the raw scores with scikit-learn gives the same values to 4 decimals. Pixel AUROC is 99.27 / 97.43 / 98.90; the paper gives 99.2 / 97.1 / 98.8. AU-PRO@0.30 is 95.21 / 94.11 / 92.99; the paper gives 97.1 / 92.9 / 95.5. Neither is part of the gate.

## 3. The tolerance question

| | Subject PDF (§7, GO/NO-GO 1) | Frozen rule (`configs/reproduction.toml`) |
|---|---|---|
| Wording | "PatchCore reproduit sur 3 catégories à ± 1 point des valeurs publiées" | each category within ± 2, mean of the three within ± 1 |
| Origin | original subject | project review [chunk08.md](chunk08.md), GO/NO-GO 1. It argues that ± 1 can be too strict for a single category, and that screw moves by 1.7 points between coreset sizes in the paper |
| Fixed when | before the project | commit `7442aaf`, 29 Dec 2026 14:49 UTC, **two hours before the run** (16:55 UTC). Unchanged since |
| Verdict | FAIL (screw −1.09) | PASS |

Your decision is needed on one question: does the frozen rule stand for GO/NO-GO 1, or does the subject's ± 1 apply? Nothing was changed after the results were seen, whatever the answer.

## 4. Proposed diagnostic (not run, needs approval)

**Question.** Is screw's −1.09 a gap between the paper's table and the authors' released code, or a difference in our pipeline?

**Run.** The authors' own code (amazon-science/patchcore-inspection, commit `fcaa92f`), from their command line. Category screw only. The same settings as the gate: WRN50, layer2 + layer3, 1 % coreset, seed 0, resize 256 / crop 224. faiss-cpu is already installed. About 5–10 minutes on this CPU.

**Reading.**
- About 95.3: the gap comes from the paper's table, not from our code. Our code agreed with theirs on synthetic images, including identical coreset indices ([check.json](../results/patchcore_reference/check.json)).
- About 96.4: there is a difference in our pipeline, to be found.

**What it does not do.** It does not change the gate or its verdict. It is reported in its own file, outside `results/reproduction/`.

**Needs:**
- a clone of the reference repository from GitHub (a download, to be approved);
- your go-ahead.

## 5. Evidence

All links point to commit `9122dec`, where the results were committed.

| Item | Link |
|---|---|
| Final report: configuration, runtime and memory, limitations | [MILESTONE2_FINAL_REPORT.md](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/docs/MILESTONE2_FINAL_REPORT.md) |
| Gate record: per-category metrics, gaps, verdict, dataset readiness | [gate.json](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/gate.json) |
| Raw scores, one row per test image (ID, defect type, label, score) | [screw](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/screw/scores.csv), [pill](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/pill/scores.csv), [capsule](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/capsule/scores.csv) |
| Run records: commit, config hash, image IDs, versions, hardware, runtimes, peak RAM, bank size | [screw](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/screw/record.json), [pill](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/pill/record.json), [capsule](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/capsule/record.json) |
| Dataset evidence: MVTec AD FULL_PASS, 15/15 categories, 5,354 / 1,725 images | [mvtec_ad_check.json](https://github.com/fyassine01/lightshift-patchcore/blob/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/datasets/mvtec_ad_check.json); archive SHA-256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` and the decode check are in the final report §1 |
| Memory samples during the run, runner console | [monitoring/](https://github.com/fyassine01/lightshift-patchcore/tree/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/monitoring) |
| Previous NOT RUN gate record, kept | [history/](https://github.com/fyassine01/lightshift-patchcore/tree/9122dec3498b5124686f1d02a7b25f4c7649fbc6/results/reproduction/history) |
| Verification checklist, "Milestone 2 gate" section | [VERIFICATION.md](VERIFICATION.md) |

## 6. CI (GitHub Actions, `verify.yml`)

| Commit | Content | Run | Result |
|---|---|---|---|
| `0c44d6d` | dataset readiness fix (before the run) | [52558304485](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52558304485) | success |
| `9122dec` | gate results and final report | [52572642307](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52572642307) | success |
| `ce53a33` | CI result recorded | [52573245396](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52573245396) | success |

Local regression suite after the run:
- **The way CI runs it:** 121 tests OK, 2 skipped.
- **With `MVTEC_AD_ROOT` set:** 121 OK, 1 skipped. The one skipped test needs a clone of the reference code.

## 7. Limitations to keep in mind

- **One seed (0), as the gate defines.** How much screw varies across coreset seeds is not measured.
- **Memory pressure during screw.** Only about 1.6 GB of RAM was free and the pagefile grew. Screw's runtime may include paging, and the peak working set understates the memory a run needs. The AUROC values are not affected.
- **Pixel metrics.** AU-PRO is our own implementation and was not compared with the paper's procedure.

## 8. Reproduce

```powershell
.venv\Scripts\python experiments\verify_datasets.py mvtec_ad --out results\datasets\mvtec_ad_check.json
git status --short                      # must be empty
.venv\Scripts\python experiments\reproduce_patchcore.py
.venv\Scripts\python -m unittest discover -s tests -t . -v
```

The dataset goes in `C:\datasets\LightShift-PatchCore\MVTec-AD`, or you can set `MVTEC_AD_ROOT`. Licence: CC BY-NC-SA 4.0, accepted by each user on mvtec.com. The data is not in the repository.
