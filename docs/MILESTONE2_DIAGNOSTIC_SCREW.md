# Milestone 2 diagnostic: the authors' code on MVTec AD screw

For the teacher. Branch `milestone-2-diagnostic`, created from the reviewed commit `d748074`. Run on 29 December 2026, 17:54:59–18:00:22, at commit `95621c1`, clean tree.

**This diagnostic does not change the gate.** `results/reproduction/`, `gate.json`, the frozen protocols and the targets are untouched. The gate's PASS under the frozen rule stands, and so does its screw value of 95.3064.

## 1. Result

Image AUROC on screw (%), at the gate's settings: WideResNet-50 layer2 + layer3, 1 % approximate greedy coreset, k = 1, seed 0, resize 256 / crop 224, CPU.

| Source | Screw AUROC | Minus paper (96.4) |
|---|---:|---:|
| Paper, Table S1, PatchCore-1 | 96.4 | — |
| **Authors' code** (patchcore-inspection `fcaa92f`, their command line) | **97.3970** | **+0.997** |
| Our implementation (the gate) | 95.3064 | −1.094 |

- The authors' code is **2.09 points above ours** and 1.00 point above the paper.
- Their AUROC (their `metrics.py`) and the AUROC recomputed from their raw per-image scores are identical.
- The 160 test images, their order and their labels are identical to the gate's.

This is neither of the two outcomes expected in the handover (about 95.3 or about 96.4). As agreed, it is documented here without changing any setting.

## 2. What the scores show

| Comparison, per image | Value |
|---|---|
| Spearman rank correlation, authors vs ours | 0.930 |
| Pearson correlation | 0.952 |
| Ratio authors / ours (√ of their squared L2 / our L2), good images | median 0.651 (5–95 %: 0.575–0.715) |
| Same ratio, defective images | median 0.562 (5–95 %: 0.463–0.666) |

The authors' scores are smaller than ours by a fairly steady factor, and the factor is smaller on defective images than on good ones. Coreset randomness would scatter the scores, not rescale nearly all of them, so **the features themselves differ**. AUROC per defect type, authors vs ours:

| Defect type | Authors | Ours |
|---|---:|---:|
| manipulated_front | 98.58 | 96.65 |
| scratch_head | 98.48 | 97.36 |
| scratch_neck | 99.32 | 99.51 |
| thread_side | 90.88 | 85.15 |
| thread_top | 99.47 | 97.35 |

## 3. Cause found in the code (confirmed at code level)

The authors' command line builds the backbone with `patchcore.backbones.load("wideresnet50")`, which is `torchvision.models.wide_resnet50_2(pretrained=True)`. torchvision returns the model **in training mode**. `PatchCore.load()` then calls `NetworkFeatureAggregator.feature_dimensions((3, 224, 224))`, which runs one forward pass on an all-ones image to read the layer sizes. In training mode, that pass **updates the BatchNorm running statistics** (momentum 0.1). The model is switched to `eval()` only later, in `_embed()`, so every training and test image is then encoded with the altered statistics.

`experiments/check_reference_batchnorm.py` reproduces exactly these calls, with no data and no metric ([batchnorm_check.json](../results/diagnostics/screw_reference/batchnorm_check.json)):
- the backbone is in training mode after `load`;
- **43 of the 53 BatchNorm layers change**: all of them from `bn1` to `layer3.5.bn3`, none in layer4;
- for example, `layer3.5.bn3` running variance changes by up to 6.9 %.

**Our implementation does not do this.** It puts the backbone in `eval()` before any forward pass, so it keeps the pretrained ImageNet statistics.

**Why the earlier equivalence check missed it.** `experiments/check_patchcore_reference.py` ([check.json](../results/patchcore_reference/check.json)) handed the reference **our** backbone, already in `eval()`, so the update never happened there. Its "identical" result holds for that setup only, not for the authors' command line as released. The verification checklist now says so.

**Not tested.** Whether this BatchNorm update explains the whole +2.09 was not tested; that would need another run, which is not authorised. Two execution differences remain:
- torch used 6 threads here and 12 in the gate;
- data loading used 8 worker processes here and 0 in the gate.

Neither changes the model, and neither is expected to rescale the scores. But they were not isolated either.

## 4. What this means for the tolerance question

1. **The frozen gate is unaffected.** It measured our implementation as frozen and was accepted. Nothing here changes its numbers or its verdict.
2. **Even the authors' own code is at the edge of ± 1.** At the gate's settings it gives +0.997 against the paper's screw value, inside ± 1 by 0.003. Our implementation is at −1.094. A per-category ± 1 tolerance is therefore tight even for the original implementation on this category.
3. **Our implementation is not equivalent to the authors' released command line on real data.** The difference is a side effect in the reference code: a forward pass in training mode before evaluation. It is not part of the method as the paper describes it. Which behaviour the project should reproduce is a decision, not a fact (§6).
4. **The authors' scripts never list this exact configuration.** `sample_training.sh` at `fcaa92f` gives WR50 at 224 px with a **10 %** coreset (seed 0), and WR50 with a **1 %** coreset only at 320 px (resize 366, seed 22). Which command produced Table S1's 1 % row at 224 px is not stated in the repository.

## 5. How it was run

**Reference.** https://github.com/amazon-science/patchcore-inspection cloned to `%USERPROFILE%\lightshift-ref\patchcore-inspection`, outside the project. HEAD is `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`, the tree is clean, and the Apache-2.0 `LICENSE` is kept. The clone takes 4.4 GB, because the repository contains pretrained models (2.2 GB in its history and 2.2 GB checked out); none of them is used. The run used `PYTHONDONTWRITEBYTECODE=1`, so the clone stayed unmodified.

**Settings, checked in the authors' code before the run:**

| Setting | Where | Value |
|---|---|---|
| Backbone | `backbones.py` | `models.wide_resnet50_2(pretrained=True)` = torchvision IMAGENET1K_V1, loaded from the cached file, SHA-256 `95faca4d…50b8` (checked; nothing downloaded) |
| Layers | CLI `-le layer2 -le layer3` | forward hooks on the last block of layer2 and layer3 |
| Pre-processing | `datasets/mvtec.py` | `convert("RGB")`, Resize(256), CenterCrop(224), ImageNet normalisation; files sorted |
| Embedding | `common.py` | per-layer adaptive average pooling to 1024, then to 1024; patch size 3, stride 1 |
| Coreset | `sampler.py`, CLI `-p 0.01 approx_greedy_coreset` | 1 %, 10 random starting points, random projection to 128 dims |
| Seed | CLI `--seed 0` | `fix_seeds(0)` before the backbone is built |
| k | `patchcore.py` | **always 1.** `run_patchcore.py` passes `anomaly_scorer_num_nn=…`, but `PatchCore.load()` expects `anomaly_score_num_nn`, so the value goes to `**kwargs` and the default 1 is used |
| Nearest neighbour | `common.py` | faiss `IndexFlatL2`, exact, squared L2, CPU, 8 faiss threads |
| Image score | `patchcore.py` | maximum patch score |
| AUROC | `run_patchcore.py`, `metrics.py` | sklearn `roc_auc_score` on min-max normalised scores (same ranking as the raw scores) |

**Command.** The authors' `bin/run_patchcore.py`, unmodified, started by [experiments/diagnose_screw_reference.py](../experiments/diagnose_screw_reference.py):

```
--seed 0 --log_group screw_wr50_p001 --log_project milestone2_diagnostic <out>/reference_run
patch_core -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1024 --target_embed_dimension 1024 --anomaly_scorer_num_nn 1 --patchsize 3
sampler -p 0.01 approx_greedy_coreset
dataset --resize 256 --imagesize 224 -d screw mvtec C:/datasets/LightShift-PatchCore/MVTec-AD
```

Everything not listed was left at the authors' command-line default: batch size 2, 8 data-loader workers, 8 faiss threads, no augmentation, mean pre-processing and aggregation, max patch score.

**Shims (exact contents):**
1. **`timm` placeholder.** `backbones.py` starts with `import timm`, and timm is not installed. timm appears only inside the eval strings of other backbones (resnet200, vit_*, efficientnet_*, …), never in the `wideresnet50` path. Contents: `sys.modules.setdefault("timm", types.ModuleType("timm"))`.
2. **CPU device.** `--gpu` is `multiple=True, default=[0]`, so the command line cannot give an empty list, and `cuda:0` does not exist on this machine. Contents: `run_patchcore.main.main(args=cli, default_map={"gpu": []}, standalone_mode=False)`. The authors' `set_torch_device([])` then returns the CPU.
3. **Two pass-through observers**, because `run_patchcore.py` does not save per-image scores. They wrap `PatchCore._predict_dataloader` and `metrics.compute_imagewise_retrieval_metrics`: each calls the original, keeps a copy of its scores, labels and image paths, and returns the original result unchanged.

**Attempts.** The first attempt (17:53) stopped inside click's argument parsing, before any computation (`No such command '--seed'`). The launcher had put the options after `RESULTS_PATH`. It was fixed in `95621c1`, using the order of the authors' `sample_training.sh`, and the second attempt is the result above. Both console logs are kept.

**Runtime and memory.**
- 310 s in total.
- Main process: peak working set 4.02 GB, peak committed 6.32 GB.
- 16 data-loader worker processes (8 for training, 8 for test): about 0.29 GB each. At most 4.35 GB summed over all Python processes.
- System free RAM: 1.6 GB at its lowest.

## 6. Decisions for the teacher (none taken)

1. **Tolerance for GO/NO-GO 1:** the frozen ± 2 per category with ± 1 on the mean, or the subject's ± 1 per category.
2. **Which behaviour to reproduce:** the method with the pretrained BatchNorm statistics (ours), or the authors' command line including the BatchNorm side effect. Changing ours would be a change of method, so it would need a new, pre-declared gate run. The accepted gate would stay as it is.
3. **Optional follow-up, to attribute the +2.09:** run our implementation on screw with the authors' BatchNorm update replicated, and/or the authors' code with a backbone already in `eval()`. Each is one run of about 5 minutes and needs approval.

## 7. Evidence

| File | Content |
|---|---|
| [results/diagnostics/screw_reference/summary.json](../results/diagnostics/screw_reference/summary.json) | AUROCs, comparison, command, shims, effective settings, versions, weights SHA-256, reference commit and clean flag, our commit at start, runtime, peak memory |
| [results/diagnostics/screw_reference/scores.csv](../results/diagnostics/screw_reference/scores.csv) | per test image: image ID, defect type, label, the authors' raw score (squared L2), its square root, their normalised score, our gate score |
| `results/diagnostics/screw_reference/reference_run/` | the authors' own output (`results.csv`) |
| [results/diagnostics/screw_reference/batchnorm_check.json](../results/diagnostics/screw_reference/batchnorm_check.json) | the BatchNorm check, per changed layer |
| `results/diagnostics/screw_reference/monitoring/` | 5-second memory samples; console logs of both attempts |

Redaction: in `summary.json` and the two console logs, the Windows user folder is written `%USERPROFILE%`; nothing else was changed. The unredacted originals are kept outside the repository, in `%USERPROFILE%\lightshift-ref\diagnostic_originals\`, with SHA-256 `5b30ab59…228a` (summary.json), `4145c5ad…0c14` (console_attempt1), `fbabbf29…ba5b` (console_attempt2).

CI: GitHub Actions `verify.yml` on `c669d45`, [run 52581789484](https://github.com/fyassine01/lightshift-patchcore/actions/runs/52581789484), success. Regression suite locally: 121 tests OK, 2 skipped.

## 8. Reproduce

```powershell
git clone https://github.com/amazon-science/patchcore-inspection $env:USERPROFILE\lightshift-ref\patchcore-inspection
git -C $env:USERPROFILE\lightshift-ref\patchcore-inspection checkout fcaa92f124fb1ad74a7acf56726decd4b27cbcad
$env:PYTHONDONTWRITEBYTECODE = "1"
.venv\Scripts\python experiments\diagnose_screw_reference.py --reference $env:USERPROFILE\lightshift-ref\patchcore-inspection
.venv\Scripts\python experiments\check_reference_batchnorm.py --reference $env:USERPROFILE\lightshift-ref\patchcore-inspection --out results\diagnostics\screw_reference\batchnorm_check.json
```

The launcher refuses to run if the clone is not a clean checkout of `fcaa92f`, or if `summary.json` already exists in the output folder.
