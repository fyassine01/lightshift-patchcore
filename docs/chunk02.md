# Chunk 02: Section 2, "Idée centrale en trois temps" (page 1)

**Verdict: the idea is sound, but one formula is wrong and the main hypothesis is worded too strongly.**

1. ❌ The B3 threshold formula is reversed. As written, it flags at least 95 % of the *normal* images instead of at most 5 %.
2. ❌ B3 cannot work with 5 images at α = 5 %. The minimum is 19.
3. ⚠️ "Mostly calibration drift, not ranking loss" is not what the closest studies find: both happen.
4. ⚠️ B2 and B3 need *separate* target images. The PDF never says so.

Legend: ✅ confirmed · ⚠️ partly true or needs rewording · ❌ wrong · 🧪 checked by my own calculation or small test

## Claim by claim

### Intuition

| # | Claim in the PDF | Status | Evidence |
|---|---|---|---|
| 1 | Channel mean and variance encode low-level appearance | ✅ | [Pan et al. 2018, IBN-Net](https://doi.org/10.1007/978-3-030-01225-0_29): style sits in feature-map means and variances. They place it mainly in *shallow* layers, so layer2 should be more affected than layer3. |
| 2 | A lighting change shifts and scales these statistics | ⚠️ 🧪 | Partly. In my test, matching each channel's mean and standard deviation removed 40 to 82 % of the feature change. The rest is not a simple shift and scale. |
| 3 | Distances then grow *everywhere*, healthy areas included | ⚠️ 🧪 | Depends on the shift. Warm colour: scores of all patches rose, by about 25 %. Brightness, gamma, contrast, shading: 0 to 7 % only. |
| 4 | The threshold becomes wrong | ✅ | [Choi, arXiv 2612.09701](https://arxiv.org/abs/2612.09701): with a fixed threshold, false positives go from 8.7 % to 86.6 % after a real lighting change. |

### Ranking vs calibration

| # | Claim in the PDF | Status | Evidence |
|---|---|---|---|
| 5 | AUROC measures ranking and does not depend on the threshold | ⚠️ 🧪 | True if all test images share one lighting. If lightings are *mixed*, a pure score shift also lowers AUROC (0.92 to 0.84 in my simulation). Compute AUROC per lighting condition. |
| 6 | Calibration is measured by FPR/F1 at a fixed threshold | ⚠️ 🧪 | FPR: yes. F1 alone can mislead: in my simulation it *rose* from 0.75 to 0.84 while FPR went from 5 % to 25 %. Use FPR first, then recall, then F1. |
| 7 | The literature often mixes the two problems | ⚠️ | Less true since 2026. [Efe & Temizel, arXiv 2610.18295](https://doi.org/10.48550/arXiv.2610.18295) separate them explicitly, with PatchCore. |
| 8 | Hypothesis: most of the degradation is calibration drift | ⚠️ | Existing evidence is mixed (next section). Keep it as a hypothesis to falsify, not as an expected result. |

**Evidence on the hypothesis (claim 8):**

- **Against:** for PatchCore on MVTec LOCO with brightness and zoom changes, [Efe & Temizel](https://doi.org/10.48550/arXiv.2610.18295) find a 9.7-point AUROC drop. Of this, 7.1 points are ranking loss and 2.6 are score shift.
- **Against:** on M2AD, [Choi](https://arxiv.org/abs/2612.09701) also sees AUROC fall from 71.8 % to 57.0 %. Even a threshold set with the labels then misses 89.7 % of defects, so fixing the threshold alone is not enough.
- **For:** the same study shows a huge threshold failure (claim 4). In my test on the brick texture, warm colour left AUROC at 1.00 but pushed FPR from 2.5 % to 100 %.

### The four bricks

| Brick | Status | What to fix |
|---|---|---|
| **B1** Invariant bank | ✅ | Correct, and the constant coreset budget is good practice. Risk to add: a bank that ignores colour may also miss colour defects. |
| **B2a** "type AdaBN" | ⚠️ | [AdaBN](https://arxiv.org/abs/1603.04779) replaces the statistics in *every* BatchNorm layer inside the network. B2a only rescales the output features. Say "inspiré d'AdaBN", or test real AdaBN as an extra variant. |
| **B2b** Instance normalisation | ⚠️ | Needs no target data: correct. Known cost: it also removes useful content ([Pan et al. 2018](https://doi.org/10.1007/978-3-030-01225-0_29)). A large defect changes the image's own statistics, so it can be partly normalised away. |
| **B2c** "type CORAL" | ⚠️ | [CORAL](https://doi.org/10.1609/aaai.v30i1.10306) transforms *source to target*. B2c does the opposite, a direction its authors tried and found less good. It also needs regularisation: 1,536 channels from at most 20 images. |
| **B3** Conformal threshold | ❌ | Reversed formula and n too small (next section). The guarantee itself is right: marginal FPR ≤ α under exchangeability ([Bates et al. 2023](https://doi.org/10.1214/22-aos2244)). |
| **B4** Adapter | ⚠️ | Two versions of the same patch only give *positive* pairs. Without negatives (other patches) or a regulariser, the adapter can collapse to a constant output. |

**Prior work to cite for B2.** The MVTec-C authors already combine PatchCore with a feature alignment module: [Wang et al. 2024](https://doi.org/10.52396/JUSTC-2022-0165) (not read in full). [Cao et al. 2023](https://doi.org/10.1109/iccv51070.2023.00599) also align feature distributions at inference, on a different base model.

## B3: the formula error in detail 🧪

The PDF says: threshold = the ⌈(n+1)(1−α)⌉-th **largest** score. It must be the ⌈(n+1)(1−α)⌉-th **smallest**.

Real false-positive rate, exact values confirmed by 200,000 simulated draws:

| α | n | As written in the PDF | Corrected | Range of the corrected FPR for one calibration set (5th to 95th percentile) |
|---|---|---|---|---|
| 5 % | 5 or 10 | impossible | impossible | no finite threshold |
| 5 % | 19 | 95.0 % | 5.0 % | 0.3 to 14.6 % |
| 5 % | 20 | 95.2 % | 4.8 % | 0.3 to 13.9 % |
| 5 % | 50 | 96.1 % | 3.9 % | 0.7 to 9.1 % |
| 5 % | 100 | 95.0 % | 5.0 % | 2.0 to 8.9 % |
| 10 % | 9 | 90.0 % | 10.0 % | 0.6 to 28.3 % |
| 10 % | 20 | 90.5 % | 9.5 % | 1.8 to 21.6 % |

- **Minimum n = ⌈1/α⌉ − 1:** 19 images for α = 5 %, 9 for 10 %, 99 for 1 %. With n = 5, the smallest possible α is 16.7 %.
- **The guarantee is an average over calibration sets.** One given set of 20 images can give 14 % false positives. Report this spread, not only the mean.

## B2 + B3: do not reuse the same images 🧪

If the images used to estimate the alignment (B2) also calibrate the threshold (B3), their scores are artificially low and exchangeability is broken. In my test, reusing the same 20 images for B2c and B3 gave **100 % false positives** for a target of about 5 %. I did not run the version with separate images, so part of this may come from the covariance estimate itself; the rule below follows from the exchangeability condition, not from this test alone.

Rule to add: split the target images into two disjoint groups, for example 10 for B2 and 20 for B3. The real need is therefore about 30 images for B2 + B3 at α = 5 %, not "5 à 50".

## About my small test

- **Setup:** PatchCore-style scoring on layer2 + layer3 of a pretrained WideResNet-50, 5 % coreset, 2 texture photos (brick, grass), 6 synthetic shifts, 40 normal and 40 defective crops per condition, one seed.
- **What it supports:** the direction of claims 2 and 3, and the warnings on B2.
- **What it does not support:** any claim about MVTec AD, or which brick is best. Defects were trivial to find on brick (AUROC 1.00) and almost undetectable on grass (0.57). The photos are greyscale, which exaggerates the warm-colour effect, and these weights were trained with image augmentation, which may reduce the others.
- **A warning for the pilot:** B2a with 10 images raised false positives even with *no* lighting change (brick 2.5 % to 90 %, grass 5 % to 22.5 %). Always test each brick on unshifted images too.

## Corrected text (ready to paste)

**Intuition and hypothesis**

> Un changement d'éclairage modifie notamment la moyenne et la variance des canaux. Selon le type de décalage, les distances au plus proche voisin peuvent alors augmenter, y compris sur les zones saines, et le seuil choisi sous l'éclairage de référence n'est plus valable.
>
> • Problème de classement : les images défectueuses restent-elles mieux classées que les normales ? Mesuré par l'AUROC, calculé séparément pour chaque éclairage.
> • Problème de calibration : le seuil de référence reste-t-il valable ? Mesuré d'abord par le FPR à seuil fixé, puis par le rappel et le F1.
>
> Hypothèse de travail (à falsifier) : une part mesurable de la dégradation provient de la dérive de calibration et peut être corrigée sans réentraînement. Le projet quantifie cette part par rapport à la perte de classement, selon le type et la sévérité du décalage.

**Table rows**

| Brique | Principe | Besoin en données cible |
|---|---|---|
| B2, Alignement de statistiques | Normaliser les caractéristiques de test pour que leurs statistiques par canal correspondent à celles de la source. Variantes : (a) statistiques estimées sur k images normales cibles (inspiré d'AdaBN) ; (b) normalisation par image (sans donnée cible) ; (c) alignement de covariance régularisé (inspiré de CORAL, appliqué de la cible vers la source) | 0 à 20 images normales, distinctes de celles de B3 |
| B3, Seuil conforme | Calibrer le seuil sur n images normales cibles : seuil = le ⌈(n+1)(1−α)⌉-ième **plus petit** score parmi ces n scores ; une image est rejetée si son score dépasse strictement le seuil. Garantie marginale : FPR ≤ α si les images sont échangeables | n ≥ ⌈1/α⌉ − 1, soit au moins 19 images pour α = 5 % (9 pour α = 10 %) |
| B4 (optionnelle), Adaptateur appris | Petit module résiduel (convolution 1×1) sur caractéristiques gelées, entraîné par perte contrastive : paires positives = deux versions photométriques d'un même patch normal ; paires négatives = autres patchs | Aucune (images sources) |

## Coverage

The papers came to me as an automatic summary of their text, so check an exact number against the paper before you reuse it. The MVTec-C article could not be opened, so I know its alignment module only from its abstract.
