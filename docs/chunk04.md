# Chunk 04: Sections 4.1 and 4.2, "Données" and "Protocole" (page 2)

**Verdict: the dataset facts are correct. The protocol has gaps that would block your main method (B2 + B3) on MVTec AD 2.**

1. ❌ **B2a, B2c and B3 may be impossible on the MVTec AD 2 server.** They need to know the lighting of each test image. There, lighting is mixed at random and I found no published label.
2. ❌ **One week is too short for the server.** The only limit I found is 2 submissions per week.
3. ❌ **"Validation" is not defined.** The PDF does not say which images, or where its defects come from.
4. ⚠️ **"Strictly separate" must mean separate *scenes*,** not just separate images.
5. ⚠️ **Too few normal test images** to prove FPR ≤ 5 % per category.

Legend: ✅ confirmed · ⚠️ incomplete · ❌ blocking problem · ❔ not verified · 🧪 my own calculation

## 4.1 Data: claim by claim

| # | Claim in the PDF | Status | Evidence and comment |
|---|---|---|---|
| 1 | Synthetic shifts let you control the cause | ✅ | True, and masks stay valid because pixels do not move. But MVTec AD is not a perfect "single lighting" reference: for some objects the lighting was [changed on purpose](https://doi.org/10.1007/s11263-020-01400-4). |
| 2 | Shifts: gamma, brightness, contrast, colour temperature, shading | ⚠️ | *Grid*, *screw* and *zipper* exist [only in greyscale](https://doi.org/10.1007/s11263-020-01400-4). Colour temperature makes no physical sense there: use the 12 colour categories. |
| 3 | 3 to 5 severity levels | ⚠️ | Give the exact parameter values. Without them nobody can reproduce the shifts. |
| 4 | MVTec AD 2 has *real* lighting changes | ✅ | Every scene was captured under [at least four lightings](https://doi.org/10.48550/arXiv.2503.21622). Training and validation use regular lighting only. |
| 5 | Official evaluation goes through the public server | ✅ | [MVTec page](https://www.mvtec.com/company/research/datasets/mvtec-ad-2). Exception: TESTpub has public ground truth and can be evaluated locally. |
| 6 | Check the submission rules first | ✅ | Right, and urgent. The [VAND 3.0 challenge](https://arxiv.org/abs/2509.17615) allowed 2 submissions per week. A [November 2026 paper](https://arxiv.org/abs/2611.01230) still mentions submission limits. ❔ I could not read today's exact limit: check it after logging in. |
| 7 | Non-commercial licence | ✅ | CC BY-NC-SA 4.0 for both MVTec AD and MVTec AD 2. "SA" matters: if you publish shifted images, they must keep the same licence. Publish the *code* that creates them instead. |
| 8 | VisA (optional): other categories | ✅ | [12 objects, 9,621 normal and 1,200 defective images, CC BY 4.0](https://registry.opendata.aws/visa/). It has a better use than "facultatif" (see validation, below). |

### Missing: a dataset where B2 + B3 can really be tested

| Dataset | Real lighting change | Lighting known per test image | Enough normal images for B3 |
|---|---|---|---|
| MVTec AD + synthetic shifts | no | yes | only by holding out training images |
| MVTec AD 2, TESTpub | yes | to check in the files | no (at most 12 per lighting, [Choi 2026](https://arxiv.org/abs/2612.09701)) |
| MVTec AD 2, server | yes | not documented | not applicable |
| **M2AD** | yes, 10 lightings | expected, to check in the files | yes |

[M2AD](https://arxiv.org/abs/2505.10996) has 119,880 images: 999 specimens, 10 categories, 12 views, 10 lightings. Two warnings:
- A [public copy](https://huggingface.co/datasets/Darren1988/M2AD) weighs 164 GB. Take one view and a few categories. That copy says Apache-2.0; confirm the licence with the authors.
- Its standard protocol trains on *all* lightings. You must define your own: train on one lighting, test on the others.

## 4.2 Protocol: claim by claim

| # | Claim in the PDF | Status | Comment |
|---|---|---|---|
| 9 | Train on reference lighting, normal images only | ✅ | Correct. |
| 10 | Test on reference and shifted lighting | ✅ | Correct. Always report both, because a brick can hurt unshifted images. |
| 11 | Target images strictly separate from the test | ⚠️ | Right idea, but three separations are needed (next section). |
| 12 | Hyperparameters chosen on synthetic "validation" shifts | ❌ | Not defined. MVTec AD has no validation split. Choosing by AUROC also needs *defective* images, which cannot come from the test set. |

### Problem 1: the server mixes the lightings

In TESTpriv,mix, each image has a random lighting, drawn from [4 to 6 conditions per category](https://arxiv.org/abs/2509.17615). I found no source saying that the condition is given.

| Method | Possible on TESTpriv,mix without the lighting label? |
|---|---|
| Vanilla, B1, B2b (per image) | yes |
| B2a, B2c (target statistics) | no, unless all lightings are pooled |
| B3 (threshold per lighting) | no, only one global threshold for the mixture |

**Fix:** send vanilla, B1 and B2b to the server. Evaluate B2a, B2c and B3 on M2AD and on synthetic shifts. Do not try to guess the lighting from the test images without stating it clearly in the report.

### Problem 2: number of submissions 🧪

Section 4.3 lists at least 7 methods. At 2 submissions per week, that is 4 weeks, but Section 7 gives the server one week (week 11). Start in week 8, or submit only 2 or 3 methods.

### Problem 3: three separations, not one

1. **Scene.** On MVTec AD 2 and M2AD, the same scene or specimen appears under several lightings. If it is in the calibration set under one lighting and in the test under another, there is leakage. Split by scene or specimen ID. For synthetic shifts, split by *original* image.
2. **B2 and B3.** The images that estimate the statistics must not calibrate the threshold (see chunk 02).
3. **Bank and calibration.** Images inside the memory bank have scores close to zero. They cannot be used to calibrate the threshold.

### Problem 4: where do the validation defects come from?

**Fix:** use VisA with synthetic shifts as the development set. Choose every hyperparameter there, freeze it, then evaluate on MVTec AD without any change. This removes the leak completely.

### Problem 5: too few normal test images 🧪

If **no** normal image is flagged, this is what you can claim at 95 % confidence:

| Normal test images | You can only claim |
|---|---|
| 12 (*toothbrush*) | FPR < 22.1 % |
| 32 | FPR < 8.9 % |
| 59 | FPR < 5.0 % |
| 467 (all of MVTec AD) | FPR < 0.7 % |

**Fix:** report FPR over all categories together with a confidence interval, and give per-category values as indicative only. Hold out some training images as extra normal test images where the category is large enough.

### Practical warning: do not cache the features 🧪

15 categories × 25 shifted conditions means about 43,000 test images. Their layer2 + layer3 features take about 208 GB. Store the scores and anomaly maps instead. Extracting the features takes about one hour on a small 2-core CPU at 224 px.

## Corrected text (ready to paste)

**4.1 Données**

> • **MVTec AD + décalages synthétiques** (analyse contrôlée) : gamma, luminosité, contraste, température de couleur et gradient d'ombrage, avec 3 à 5 niveaux de sévérité dont les paramètres exacts sont publiés. La température de couleur est limitée aux 12 catégories en couleur (grid, screw et zipper sont en niveaux de gris).
> • **VisA + décalages synthétiques** (développement) : choix de tous les hyperparamètres.
> • **M2AD** (validation externe principale, éclairages réels) : sous-ensemble à une seule vue ; entraînement sous un éclairage, test sous les autres ; séparation par spécimen. Licence à confirmer auprès des auteurs.
> • **MVTec AD 2** (validation externe complémentaire) : évaluation locale sur TESTpub ; soumission au serveur des seules méthodes qui ne nécessitent pas de connaître l'éclairage de chaque image. Le quota de soumissions est vérifié dès la semaine 1. Licence CC BY-NC-SA 4.0.

**4.2 Protocole**

> Entraînement sous éclairage de référence uniquement (images normales). Test sous éclairage de référence et sous éclairages décalés, avec des résultats rapportés pour les deux.
>
> Les images normales sont réparties en quatre groupes disjoints : banque mémoire, estimation des statistiques (B2), calibration du seuil (B3) et test. La séparation se fait par scène ou spécimen, et par image d'origine pour les décalages synthétiques, afin qu'une même scène n'apparaisse jamais dans deux groupes sous des éclairages différents.
>
> Les hyperparamètres sont choisis sur VisA, puis figés avant toute évaluation sur les autres jeux de données. Le FPR est rapporté toutes catégories confondues avec un intervalle de confiance ; les valeurs par catégorie sont données à titre indicatif.

## Do this first (week 1)

1. Log in to benchmark.mvtec.com and note the submission limit.
2. Download MVTec AD 2 and check whether file names give the lighting, in TESTpub and in the mixed private set.
3. Check the M2AD licence and file structure on one category.

## Coverage

The papers and pages came to me as an automatic summary of their text, so check an exact number against the source before you reuse it. The "at most 12 normal images" figure and the note on submission limits in 2026 come from search excerpts. I did not download any of the datasets, so the file names and lighting labels are still to be checked.
