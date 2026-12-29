# Chunk 01: Title and Section 1, "Pourquoi ce sujet ?" (page 1)

**Verdict: the topic holds, but one key sentence must be corrected.** The PDF says PatchCore degrades "fortement" on MVTec AD 2. The published numbers show a small drop there. The strong drops come from synthetic corruptions and from another lighting dataset (M2AD).

Legend: ✅ confirmed · ⚠️ partly true or needs rewording · ❌ contradicted · ❔ not verified

## Claim by claim

| # | Claim in the PDF | Status | Evidence |
|---|---|---|---|
| 1 | PatchCore compares test patches to a memory bank of normal patches, described by pretrained-network features | ✅ | [Roth et al. 2022](https://doi.org/10.1109/CVPR52688.2022.01392): nearest-neighbour distance per patch, ImageNet features. Missing detail: the image score is the maximum patch distance, *reweighted* by the neighbours in the bank. |
| 2 | On clean MVTec AD it is almost saturated | ✅ | Same paper, image AUROC: 99.1 (25 % coreset), 99.0 (10 %), 99.0 (1 %). |
| 3 | Gaining half a point of AUROC is "ni réaliste ni intéressant" | ⚠️ | "Ni réaliste" is wrong: the same paper already reports 99.6 with an ensemble at 320 px. "Ni intéressant" is an opinion, and a defensible one. |
| 4 | Distribution shift is its *documented* weak point | ⚠️ | Documented by later work, not by the PatchCore paper, whose stated limitation is the transferability of pretrained features. How weak it is depends on the shift (next section). |
| 5 | Lighting changes in production (ageing lamps, other machine, other station) | ❔ | Plausible, but the PDF cites no source, and I found none for these three specific causes. |
| 6 | MVTec AD 2 is captured under at least four lightings per scene | ✅ | [Heckler-Kram et al. 2026](https://doi.org/10.1007/s11263-026-02743-0): at least four lighting conditions for every object category. |
| 7 | MVTec AD 2 shows that unadapted PatchCore degrades *strongly* | ❌ | AU-PRO0.05 goes from 28.8 to 26.0 (−2.8 points). See below. |
| 8 | MVTec corruptions show that unadapted PatchCore degrades *strongly* | ✅ | [RoDA, arXiv 2503.14910](https://doi.org/10.48550/arXiv.2503.14910), at severity 5. See below. The MVTec-C benchmark itself, [Wang et al. 2024](https://doi.org/10.52396/JUSTC-2022-0165) (not read in full), was not checked for numbers. |
| 9 | The project attacks "exactement ce point", with a precise, testable angle | ⚠️ | Testable: yes. But several 2026 papers already work on this angle (last section). |

## How much does PatchCore really drop?

| Dataset | Shift | Metric | Before | After | Change |
|---|---|---|---|---|---|
| MVTec AD ([RoDA](https://doi.org/10.48550/arXiv.2503.14910)) | Synthetic contrast | image AUROC | 98.81 | 60.89 | **−37.92** |
| MVTec AD (same) | Synthetic brightness | image AUROC | 98.81 | 91.91 | **−6.90** |
| Real-IAD (same) | Synthetic brightness | image AUROC | 90.35 | 62.60 | **−27.75** |
| M2AD ([Choi, arXiv 2612.09701](https://arxiv.org/abs/2612.09701)) | Real lighting | AUROC, mean of PatchCore-type detectors | 71.8 | 57.0 | **−14.8** |
| MVTec AD 2 ([arXiv version, Table 7](https://doi.org/10.48550/arXiv.2503.21622)) | Real lighting, seen + unseen mixed | AU-PRO0.05 | 28.8 | 26.0 | −2.8 |
| AeBAD-S ([Zhang et al., arXiv 2304.02216](https://arxiv.org/abs/2304.02216)) | Real illumination | image AUROC | 75.2 | 74.6 | −0.6 |

These rows use different metrics and datasets, so compare the before/after inside a row, not across rows.

**MVTec AD 2 in context.** PatchCore has the third-smallest drop of the seven methods tested:

| Method | TESTpriv | TESTpriv,mix | Drop |
|---|---|---|---|
| RD | 26.4 | 25.0 | 1.4 |
| RD++ | 27.1 | 25.2 | 1.9 |
| **PatchCore** | **28.8** | **26.0** | **2.8** |
| DSR | 20.3 | 17.4 | 2.9 |
| SimpleNet | 21.1 | 13.7 | 7.4 |
| EfficientAD | 30.8 | 19.2 | 11.6 |
| MSFlow | 24.3 | 11.9 | 12.4 |

- PatchCore is *weak* on MVTec AD 2 in every lighting. That is dataset difficulty, not lighting sensitivity.
- TESTpriv,mix contains seen **and** unseen lighting, so the 2.8 points understate the drop on unseen lighting alone.
- The paper reports no image-level AUROC, so it cannot support an AUROC claim.

## Consequences for the project

1. **MVTec AD 2 may leave little room for improvement.** With a 2.8-point drop, a correction could disappear inside the noise. Measure the drop in the week-5 pilot, on the public test set, per lighting condition.
2. **Consider M2AD as a second real-lighting dataset.** Its lighting drop is much larger. It is not in the PDF.
3. **The angle is no longer empty.** To read and cite before claiming novelty:
   - [Choi, arXiv 2612.09701](https://arxiv.org/abs/2612.09701): threshold recalibration under lighting change, PatchCore-type detectors, M2AD. With a fixed threshold, the false-positive rate goes from 8.7 % to 86.6 %. Not conformal.
   - [Efe & Temizel, arXiv 2610.18295](https://doi.org/10.48550/arXiv.2610.18295): splits the AUROC drop into a "within-condition" part (ranking) and a "cross-condition" part (score shift), PatchCore included.
   - [SPARC, arXiv 2608.18585](https://doi.org/10.48550/arXiv.2608.18585): feature correction with at most 8 normal target images, tested on PatchCore and MVTec AD 2.

## Corrected text for Section 1 (ready to paste)

> PatchCore détecte des défauts en comparant les patchs d'une image de test à une banque mémoire de patchs d'images normales, décrits par des caractéristiques d'un réseau pré-entraîné. Sur MVTec AD, il est presque saturé (AUROC image de 99,0 à 99,1 %, et 99,6 % avec un ensemble de modèles) : un gain supplémentaire y aurait peu d'intérêt scientifique.
>
> Sa robustesse au changement de distribution est en revanche inégale. Sous corruptions synthétiques sévères de MVTec AD, son AUROC image passe de 98,8 % à 91,9 % (luminosité) et à 60,9 % (contraste). Sous éclairages réels, l'effet dépend du jeu de données : la baisse est limitée sur MVTec AD 2 (AU-PRO0.05 de 28,8 % à 26,0 %), mais forte sur M2AD pour des détecteurs de type PatchCore (AUROC moyen de 71,8 % à 57,0 %, et taux de faux positifs à seuil fixe de 8,7 % à 86,6 %). Ce projet cherche à expliquer cet écart, en séparant la perte de classement de la dérive du seuil.

## Coverage

The papers I read came to me as an automatic summary of their full text, not the text itself, so check an exact number against the paper before you reuse it. The MVTec-C article could not be opened (its site showed a security check), so its PatchCore numbers are missing here. The journal page of MVTec AD 2 confirmed 28.8, and the 26.0 comes from the arXiv version.
