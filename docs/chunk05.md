# Chunk 05: Sections 4.3 to 4.5, "Méthodes", "Métriques" and "Ablations" (pages 2 and 3)

**Verdict: a solid experimental plan. But the most important baseline is missing, and B1 could be tested on the same shifts it was trained on.**

1. ❌ **Missing baseline:** rebuild the bank with the target images. If this simple solution wins, B2 + B3 is not needed.
2. ❌ **B1 circularity:** never test B1 on a shift family used to augment its bank.
3. ❌ **3 seeds are not enough for B2 and B3.** Their main randomness is *which* target images you draw.
4. ⚠️ **MVTec AD 2 has too few categories** for your statistical tests with 7 comparisons.
5. ⚠️ **AU-PRO needs a stated FPR limit** (0.05 or 0.30).

Legend: ✅ confirmed · ⚠️ incomplete · ❌ must change · 🧪 my own calculation

## 4.3 Methods compared

| Method in the PDF | Status | Comment |
|---|---|---|
| Vanilla PatchCore | ✅ | Fix one reference configuration (backbone, resolution, coreset, layers) and never change it. |
| + B1 / + B2 (a, b, c) / + B3 alone | ✅ | Good: one brick at a time. |
| + B2 + B3 (proposed), + B1, + B4 as an option | ✅ | Add B1 + B3 to complete the B1 × B2 × B3 plan (chunk 03). |
| One model of a different kind: EfficientAD *or* Reverse Distillation | ⚠️ | The choice changes the message. On MVTec AD 2, EfficientAD loses [11.6 points of AU-PRO0.05 and RD only 1.4](https://doi.org/10.48550/arXiv.2503.21622). Choosing only EfficientAD would make PatchCore look robust. Take **RD**, or both. |
| One recent adaptation method | ⚠️ | Not named. See the table below. |

### Baselines to add

You assume that n normal target images are available. A factory would then try the simple options first:

| Baseline | Why it is needed |
|---|---|
| **T1.** Bank built only from the n target images | The most obvious solution. On MVTec AD 2 with 8 target images, a few-shot method of this type (FastRef, reimplemented) reaches [83.7 image AUROC, against 83.6 for SPARC](https://doi.org/10.48550/arXiv.2608.18585). |
| **T2.** Source bank + target patches added | Same information as B2, almost no extra work. |
| **T3.** Image correction before the network (grey-world, histogram matching) | If a pixel correction is enough, feature alignment is not needed. |
| **T4.** Simple threshold: mean + 3 standard deviations on the target images | The [MVTec AD 2 paper](https://doi.org/10.48550/arXiv.2503.21622) uses this rule, per pixel, on validation images. It shows what the conformal threshold really adds. |

T1 is not perfect: with a single image, PatchCore only reaches [83.4 ± 3.0 AUROC on MVTec AD](https://arxiv.org/abs/2303.14814). So the useful question is: **from which n does T1 beat B2 + B3?** This would be a clear and practical result.

### Which adaptation method?

| Method | Based on PatchCore? | Code | Recommendation |
|---|---|---|---|
| [ADShift / GNL, ICCV 2023](https://doi.org/10.1109/iccv51070.2023.00599) | No (RD) | [Public](https://github.com/mala-lab/ADShift) | **Take this one**: realistic in your time |
| [SPARC, 2026](https://doi.org/10.48550/arXiv.2608.18585) | Yes | Promised after acceptance | Best match. Closed-form, so reimplementation is possible |
| [RoDA, 2025](https://doi.org/10.48550/arXiv.2503.14910) | Memory-bank type | None found | Compare with published numbers only |

## 4.4 Metrics

| Metric in the PDF | Status | Comment |
|---|---|---|
| AUROC (image) | ✅ | One value per lighting condition (chunk 02). |
| AP | ⚠️ 🧪 | Depends on the defect rate. The same detector (AUROC 0.92) gets AP 0.97 at MVTec AD's 73 % defects, but 0.54 at 5 % defects. A random detector already gets 0.73. Give the defect rate next to AP. |
| F1 at the calibrated threshold | ⚠️ | Same problem, and a floor at 0.84 on MVTec AD (chunk 03). Secondary metric only. |
| Real FPR vs target α | ✅ | The key metric for B3. Average over many calibration draws. |
| **Recall at the calibrated threshold** | ❌ missing | A threshold that flags nothing has a perfect FPR. Always report recall with FPR. |
| AU-PRO "jusqu'à une limite de FPR" | ⚠️ | State the limit. [MVTec AD uses 0.30](https://doi.org/10.1007/s11263-020-01400-4), MVTec AD 2 uses 0.05. The two are not comparable. Report both. |
| Pixel AUROC | ✅ | Optional. Only [2.7 % of test pixels](https://doi.org/10.1007/s11263-020-01400-4) are defective, so it is always high. |
| "leur optimisme pour les petits défauts" | ⚠️ | True for pixel AUROC, which favours large defects. **Not** for AU-PRO: it gives every defect region the same weight precisely to avoid this. Replace "leur" with "l'optimisme de l'AUROC pixel". |
| Median and p95 latency, bank memory, calibration time | ✅ | Add bank construction time for B1. Always name the hardware. |

### Statistics

| Point | Status | Comment |
|---|---|---|
| Bootstrap confidence intervals | ✅ | Say what you resample: the categories for overall results, the images within a category for per-category results. |
| ≥ 3 seeds | ⚠️ 🧪 | Acceptable for the coreset, but a spread from 3 seeds is very uncertain: the true one can be 0.5 to 6.3 times the observed one. Use 5 or more. |
| Seeds for B2 and B3 | ❌ | Not mentioned. The calibration draw is the main source of randomness (table below). |
| Paired tests | ⚠️ 🧪 | Name the test (Wilcoxon signed-rank on categories) and correct for multiple comparisons (Holm). |

**How many calibration draws for B3?** 🧪 Error on the mean FPR at α = 5 %, n = 20:

| Draws | Error (± 1 standard error) |
|---|---|
| 3 | 2.6 points |
| 20 | 1.0 point |
| 100 | 0.5 point |
| 200 | 0.3 point |

With 3 draws you cannot tell 5 % from 8 %. For B3, use 200 draws: it is almost free, because the scores are already computed.

**Can your tests detect anything?** 🧪 Smallest p-value possible with a Wilcoxon test, when a method wins on *every* category:

| Dataset | Categories | Smallest p | Significant with 7 comparisons (needs p ≤ 0.0071)? |
|---|---|---|---|
| 3-category pilot | 3 | 0.25 | Never |
| MVTec AD 2 | 8 | 0.0078 | **Never** |
| M2AD | 10 | 0.0020 | Yes, if it wins almost everywhere |
| MVTec AD | 15 | 0.00006 | Yes |

**Fix:** choose *one* main comparison before the experiments, for example B2 + B3 against T1. Report all the others as exploratory.

## 4.5 Ablations

| # | Ablation in the PDF | Status | Comment |
|---|---|---|---|
| 1 | Layers: layer2, layer3, both | ✅ | Directly useful for QR1. |
| 2 | Coreset 1 %, 10 %, 25 %, with and without B1 | ⚠️ | A percentage is not an equal budget: 10 % of an augmented set is a bigger bank. Fix the **number of patches**. On clean data the size hardly matters ([99.0, 99.0, 99.1](https://doi.org/10.1109/CVPR52688.2022.01392)), so do this under shift. |
| 3 | Number n for B2 and B3 | ✅ | Use the separate grids from chunk 03. |
| 4 | B1 augmentations, one family at a time | ❌ | Also needs "leave one family out" (below). |
| 5 | B2 variants | ✅ | Add the mixed source and target variant (chunk 03). |
| 6 | B4 size and depth | ✅ | Only if B4 is done. "Une convolution 1×1" has no depth: define what varies. |

### The B1 circularity problem

If the bank contains gamma-augmented images and you test on gamma, you measure memory, not robustness. This already happens in the literature: the RoDA authors note that GNL does well on contrast [because its training uses AutoContrast](https://doi.org/10.48550/arXiv.2503.14910).

**Fix: leave one family out.** To test on gamma, build the bank with the 4 other families. Report two numbers: *seen* shift and *unseen* shift. Real lighting (M2AD) stays the final proof.

### Ablations to add

- **Target rate α:** 5 % and 10 %.
- **Backbone:** WideResNet-50 and ResNet-18, since Section 8 plans ResNet-18 as a fallback.
- **B2 and B3 on unshifted images:** the cost of using them when nothing changed.

### Number of runs 🧪

Layers × coreset × B1 × B2 gives 72 configurations. Do not run them all: change one factor at a time from the reference configuration, which takes about 9 configurations for the same four factors.

## Corrected text (ready to paste)

**4.3 Méthodes comparées**

> • PatchCore vanilla (référence).
> • PatchCore + B1 ; + B2 (variantes a, b, c) ; + B3 seul ; + B1 + B3.
> • PatchCore + B2 + B3 (méthode proposée) ; + B1 ; + B4 en option.
> • Références simples utilisant les mêmes images cibles : banque construite uniquement sur les images cibles ; banque source enrichie des patchs cibles ; correction photométrique de l'image avant extraction ; seuil « moyenne + 3 écarts-types ».
> • Un modèle de nature différente : Reverse Distillation (et EfficientAD si le temps le permet).
> • Une méthode d'adaptation de la littérature : ADShift/GNL (code public) ; SPARC si une réimplémentation est possible.

**4.4 Métriques**

> • Image : AUROC par éclairage ; FPR réel vs α visé et rappel au seuil calibré (métriques principales pour B3) ; AP et F1 à titre secondaire, avec le taux de défauts du jeu de test.
> • Pixel : AU-PRO jusqu'à un FPR de 0,30 et de 0,05 ; AUROC pixel à titre indicatif, car elle favorise les grands défauts.
> • Système : latence médiane et p95 (matériel précisé), mémoire et temps de construction de la banque, temps de calibration.
> • Statistiques : au moins 5 graines pour les parties stochastiques ; 200 tirages des images de calibration pour B3 et au moins 20 pour B2 ; intervalles de confiance par bootstrap sur les catégories ; test de Wilcoxon apparié avec correction de Holm ; une seule comparaison principale, fixée avant les expériences ; résultats par catégorie.

**4.5 Ablations obligatoires**

> 1. Couches utilisées (layer2 seule, layer3 seule, les deux).
> 2. Taille de la banque, en nombre de patchs identique avec et sans B1 (équivalent à 1 %, 10 %, 25 % sans B1).
> 3. Nombre d'images cibles n, avec des grilles séparées pour B2 et B3.
> 4. Augmentations de B1 : une famille à la fois, puis « toutes sauf une », avec test sur la famille exclue.
> 5. Variante de B2 (a, b, c, et statistiques source/cible mélangées).
> 6. Taux visé α (5 %, 10 %) et backbone (WideResNet-50, ResNet-18).
> 7. Effet de chaque brique sur les images non décalées.
> 8. Taille et profondeur de l'adaptateur B4 (si réalisé).

## Coverage

The papers came to me as an automatic summary of their text, so check an exact number against the paper before you reuse it. The one-image PatchCore result comes from a search excerpt of the WinCLIP supplement. I found no public code for RoDA, which does not prove that none exists.
