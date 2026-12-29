# Chunk 09 of 10: Section 8, "Organisation, calcul et risques" (page 4)

**Verdict: the team split is clear, and a free GPU is really enough for the PatchCore part. But one risk mitigation breaks your own rules, and the real bottleneck is storage, not the GPU.**

1. ❌ **"Choisir des catégories sensibles ; durcir les décalages" is result selection.** Section 5 forbids it.
2. ❌ **"Seul B4 demande un entraînement" is wrong for the whole project.** Reverse Distillation, EfficientAD and ADShift also need training.
3. ⚠️ **Storage is the bottleneck:** M2AD is 164 GB, and a Kaggle notebook keeps 20 GB.
4. ⚠️ **Six important risks are missing.**

Legend: ✅ confirmed · ⚠️ incomplete · ❌ must change · 🧪 measured on a small 2-core CPU machine

## The team

| Point | Status | Comment |
|---|---|---|
| Three roles: A data and metrics, B methods, C software | ✅ | Clear and complementary. |
| Balance | ⚠️ | B has everything critical: PatchCore, B1 to B4 *and* the ablations. If B is late, everyone waits. In the calendar of chunk 08, C takes the simple baselines and A takes the calibration draws. |
| "Chacun peut être interrogé sur tout le système" | ✅ | Excellent rule, but nothing prepares it. Add a 30-minute weekly meeting where each person explains *another* person's part. |
| Code review | ❌ missing | Every change is read by another member before it is merged. For thresholds and data splits, this is your best protection against leakage. |

## Computing

| Claim in the PDF | Status | Evidence |
|---|---|---|
| PatchCore, B2 and B3 need no training | ✅ | Correct: features, bank and statistics only. |
| Only B4 needs training | ❌ | True for *your* bricks. But Section 4.3 also plans Reverse Distillation or EfficientAD, and a literature method such as ADShift. All of them train a network. |
| A free GPU is enough | ✅ | For the PatchCore part, even a CPU can do it (table below). Use the GPU hours for the trained methods. |
| Without GPU: ResNet-18 and reduced resolution | ⚠️ | It works, but changes the scientific question. See below. |

### Free GPU limits, December 2026

| | Kaggle | Colab (free) |
|---|---|---|
| GPU | [Two T4; the P100 was retired in September 2026](https://fastero.com/blog/kaggle-gpu) | [Not guaranteed](https://research.google.com/colaboratory/faq.html) |
| Quota | [About 30 h per week and per account](https://agentdeals.dev/vendor/kaggle) | Not published |
| Session | [12 h maximum](https://agentdeals.dev/vendor/kaggle) | [12 h maximum, may stop earlier](https://research.google.com/colaboratory/faq.html) |
| Saved disk | [20 GB](https://agentdeals.dev/vendor/kaggle) | Temporary |

**Choose Kaggle as the main tool.** With one account per team member, you have about 90 hours per week. One person must not use several accounts: [Colab forbids it](https://research.google.com/colaboratory/faq.html).

### How long does it really take? 🧪

One full pass = 1,725 test images × 26 conditions (1 reference + 25 shifted) = 44,850 images, WideResNet-50, 224 px:

| Step | Per image | Full pass |
|---|---|---|
| Features | 79 ms | 1.0 h |
| Search, 1 % bank | about 17 ms | 0.2 h |
| Search, 10 % bank | about 220 ms | 2.8 h |

- Building the 10 % banks for all 15 categories takes about 0.3 h, and 0.7 h for 25 %.
- **Compute the 8 score variants (chunk 03) in the same pass**, so that features are extracted once. With a 1 % bank, everything takes about 3 hours **on a CPU**. With 10 %, about 23 hours.
- Use the 1 % bank for all exploration. On clean data it gives [99.0, the same as 10 %](https://doi.org/10.1109/CVPR52688.2022.01392).
- **Memory:** the raw features of *hazelnut* take 1.9 GB. With 4 augmented copies for B1, this becomes about 9 GB. Process them in blocks.

### Storage: the real problem

| Dataset | Size | Fits in 20 GB? |
|---|---|---|
| MVTec AD | [4.9 GB](https://www.mintlify.com/amazon-science/patchcore-inspection/training/mvtec-setup) | Yes |
| MVTec AD 2 | [30.4 GB](https://www.mvtec.com/company/research/datasets/mvtec-ad-2/downloads) | No, but each object can be downloaded alone (0.8 to 10 GB) |
| M2AD | [164 GB](https://huggingface.co/datasets/Darren1988/M2AD) | No |

**Fix:** resize the images once to 256 px, on one machine, then upload the small version as a *private* dataset. For M2AD, keep one view and 3 to 5 categories. Record the resizing method, because it changes the scores.

### The ResNet-18 fallback

- 🧪 It is about 5 times faster (15 ms against 79 ms), with 4 times fewer channels.
- At 160 px, the grid falls from 28 × 28 to 20 × 20 patches, so small defects can disappear.
- Results are not comparable with the published values, so **GO/NO-GO 1 no longer applies** as written.
- **Better fallback:** keep WideResNet-50 at 224 px, use a 1 % bank and fewer severity levels. The CPU timings above show that this is realistic.
- Keep ResNet-18 as an *ablation*: does B2 help a small network as much as a large one?

## The risk table

| Risk in the PDF | Status | Comment |
|---|---|---|
| Vanilla PatchCore cannot be reproduced | ⚠️ | "Une implémentation de référence" must be named, because they differ. The anomalib paper reports [94.7 on *screw* and 93.4 on *pill*](https://arxiv.org/abs/2202.08341), against [98.1 and 96.6](https://doi.org/10.1109/CVPR52688.2022.01392) in the original paper. With anomalib you could fail GO/NO-GO 1 with correct code. **Use the authors' code** (`amazon-science/patchcore-inspection`). |
| No measurable degradation on some categories | ❌ | See below. |
| B2/B3 do not improve | ✅ | Very good: a negative result stays useful. |
| Limited server quota | ✅ | Correct. M2AD is a better fallback than synthetic shifts only, because its lighting is real. |
| Scope too large | ⚠️ | "Core : B2 + B3 seulement" is not enough. Without the simple baselines (chunk 05), nobody can tell whether B2 + B3 is useful. The core is **vanilla + B2 + B3 + T1**. |

### The mitigation to remove ❌

> « Choisir des catégories sensibles (texture/couleur) ; durcir les décalages »

If you keep the categories where the method looks useful and increase the shift until you see an effect, the result is decided in advance. A jury will notice, because Section 5 says the opposite ("rapporter toutes les catégories").

**Replace it with:** keep all categories and all severity levels, fixed in advance, and report *where* PatchCore is robust. "PatchCore resists lighting changes on X categories out of 15" is a real result.

### Risks to add

| Risk | Probability | Mitigation | Fallback |
|---|---|---|---|
| **A simple baseline beats B2 + B3** (bank rebuilt with target images) | High | Test it from week 6 | Change the message: "from how many images is rebuilding enough?" |
| **A similar paper appears during the project** | High: at least 4 in 2026 | Search arXiv every two weeks | Insist on what stays yours: real lighting + conformal guarantee + recall |
| **M2AD unusable** (size, licence, structure) | Medium | Check one category in week 1 | MVTec AD 2 TESTpub, and RobustAD, which also has [lighting changes](https://openaccess.thecvf.com/content/CVPR2025W/VAND/html/Pemula_Robust_AD_A_Real_World_Benchmark_Dataset_For_Robustness_in_CVPRW_2025_paper.html) |
| **Leak discovered late** | Medium | Automatic tests from week 4, code review | Recompute from the saved raw scores |
| **A member is absent** | Medium | Weekly explanation, shared notes | Cut in the order given in chunk 08 |
| **GPU session stops, or results are lost** | High | Save after each category, resume automatically | Second account of another member, or CPU with a 1 % bank |

The probabilities are my judgement, not measured values.

## Corrected text (ready to paste)

> **Équipe de 3.** A : données, décalages, métriques, statistiques. B : méthodes B1–B3 et ablations. C : références simples, API, application, tests, MLOps. Toute modification est relue par un autre membre. Chaque semaine, chacun présente la partie d'un autre, afin que tous puissent être interrogés sur l'ensemble du système.
>
> **Calcul.** PatchCore, B2 et B3 ne nécessitent pas d'entraînement et peuvent s'exécuter sur CPU avec une banque de 1 %. Les méthodes de comparaison (Reverse Distillation, méthode d'adaptation) demandent un entraînement : le GPU gratuit (Kaggle, environ 30 h par semaine et par compte) leur est réservé en priorité. Les images sont redimensionnées une seule fois pour respecter les limites de stockage, et les scores bruts sont sauvegardés après chaque catégorie. Sans GPU : WideResNet-50 à 224 px avec une banque de 1 % et moins de niveaux de sévérité.

| Risque | Atténuation | Repli |
|---|---|---|
| PatchCore vanilla ne se reproduit pas | Utiliser le code des auteurs, à configuration identique, puis réécrire le scoring | Utiliser la semaine de marge |
| Pas de dégradation mesurable sur certaines catégories | Conserver toutes les catégories et des sévérités fixées à l'avance ; rapporter où PatchCore est robuste | Reformuler en étude de limites |
| B2/B3 n'améliorent pas | Analyse diagnostique QR1/QR2 : résultat négatif documenté | Publier l'étude diagnostique |
| Une référence simple fait mieux que B2 + B3 | La tester dès la semaine 6 | Étudier à partir de combien d'images elle suffit |
| Publication concurrente | Veille arXiv toutes les deux semaines | Recentrer sur la garantie conforme sous éclairage réel |
| Quota du serveur MVTec AD 2 limité | Soumissions étalées sur les semaines 8 à 10, validation préalable en synthétique | M2AD et évaluation locale sur TESTpub |
| M2AD inutilisable (taille, licence) | Vérification sur une catégorie en semaine 1 | MVTec AD 2 (TESTpub), RobustAD |
| Fuite de données découverte tard | Tests automatiques et relecture du code | Recalcul à partir des scores bruts |
| Coupure de session ou absence d'un membre | Sauvegarde après chaque catégorie, partage hebdomadaire | Réduction du périmètre selon l'ordre prévu |
| Périmètre trop large | Go/No-Go ; B4 en perspective | Noyau : PatchCore, B2, B3 et banque reconstruite sur les images cibles |

## Coverage

The Kaggle limits come from recent third-party pages that quote Kaggle's documentation: check your own quota in your Kaggle settings. My timings use a 2-core CPU and random weights, which does not change the speed. I did not time a GPU or the trained methods. I found no reliable published PatchCore result with ResNet-18 to compare.
