# Chunk 06 of 10: Section 5, "Rigueur scientifique : les pièges à éviter" (page 3)

**Verdict: this is the best section of the PDF. All five pitfalls are real and correctly described. Four important ones are missing, and one is hidden inside a tool you may use.**

1. ❌ **Missing: anomalib leaks by default.** On MVTec AD, its default setting uses the test set as validation set, so its default threshold is chosen on the test.
2. ❌ **Missing: one defective image in the calibration set.** Your FPR looks fine, but recall falls from 72 % to 45 % in my simulation.
3. ⚠️ **Drift after calibration:** the PDF says the guarantee is lost, but not how fast. It is fast.
4. ⚠️ **"Horodatées dans le dépôt" is not proof.** Git dates can be changed.

Legend: ✅ confirmed · ⚠️ incomplete · ❌ missing · 🧪 my own simulation

## The five pitfalls in the PDF

### 1. Data leakage ✅, to complete

The three examples (calibration images from the test, threshold set on the test, coreset built after mixing the splits) are all correct. The problem is common: a survey found leakage in [at least 294 papers across 17 fields](https://doi.org/10.1016/j.patter.2023.100804). The MVTec AD 2 authors also say that tuning on test data [contradicts the definition of unsupervised anomaly detection](https://doi.org/10.48550/arXiv.2503.21622).

Add these five:

| Leak | How it happens in your project |
|---|---|
| **Library default** | See "The anomalib trap" below. |
| **Score normalisation** | PatchCore's anomaly maps are normalised by default [over the entire input dataset](https://doi.org/10.48550/arXiv.2503.21622). Test images then influence each other's score. Work with *raw* scores. |
| **Same scene, other lighting** | The scene is in calibration under one lighting and in the test under another (chunk 04). |
| **Same images for B2 and B3** | The threshold becomes too low (chunk 02). |
| **Statistics from the test batch** | Computing B2 on a batch of test images uses the test. A batch can also contain many defects. |

### The anomalib trap ❌ missing

[anomalib's documentation for MVTec AD](https://anomalib.readthedocs.io/en/v1/markdown/guides/reference/data/image/mvtec.html) says that the validation set **defaults to `SAME_AS_TEST`**. Its post-processor then [computes the "optimal" threshold and the min/max](https://anomalib.readthedocs.io/en/lib-v2.6.1/markdown/guides/how_to/models/post_processor.html) from validation data. With the defaults, the threshold is therefore chosen on the test set, using its labels.

- Your "F1 au seuil source" would be much too good, and QR2 would be wrong.
- **Fix:** take only the raw scores from anomalib. Compute every threshold in your own code.
- **Test to write:** delete the test labels and check that the threshold does not change.
- Defaults change between versions. Record the exact version and check this setting.

### 2. Exchangeability of B3 ✅, to quantify

| Statement | Status | Comment |
|---|---|---|
| Calibration and test must come from the same distribution | ✅ | More precisely, they must be *exchangeable*. Independent images from the same distribution satisfy this. Consecutive frames of the same part do not. |
| Does not cover lighting that keeps drifting | ✅ 🧪 | See the table below. |
| Does not cover an FPR conditional on each image | ✅ | Correct. |
| *Not in the PDF:* no guarantee for *your* calibration set | ❌ missing | The guarantee is an average over calibration sets ([Bates et al. 2023](https://doi.org/10.1214/22-aos2244)). One set of 20 can give 14 % instead of 5 % (chunk 02). |

**How fast does the guarantee break?** 🧪 Real FPR when normal scores move up after calibration (shift in standard deviations of the normal scores):

| n | Target α | No drift | +0.5 | +1 | +2 |
|---|---|---|---|---|---|
| 20 | 5 % | 4.8 % | 11.2 % | 22.2 % | 54.9 % |
| 50 | 5 % | 3.9 % | 9.9 % | 20.9 % | 55.5 % |
| 20 | 10 % | 9.5 % | 19.9 % | 35.2 % | 70.9 % |

A drift of only half a standard deviation doubles the false positives. More calibration images do not help.

**What to do:**
- Report this curve as a result. It is a simple and useful contribution.
- Mention the known extensions as future work: [weighted conformal prediction](https://doi.org/10.1214/23-AOS2276) for drifting data, and [adaptive conformal inference](https://arxiv.org/abs/2106.00170). The second needs to know regularly whether past images were normal, which is rarely the case on a production line.
- In the application, trigger a new calibration when the average score moves away from its calibration value.

### 3. Equal budget ✅, one precision

Correct. "Taille de banque identique" must mean the same **number of patches**, not the same percentage (chunk 05). Extend the rule to *data*: every method compared must receive the same target images, including the simple baselines.

### 4. Selective reporting ✅, to extend

Reporting all categories is right. Also report:
- all configurations tried, including the abandoned ones;
- the cost on unshifted images;
- the categories where vanilla PatchCore does better.

### 5. Hypotheses never falsified ⚠️

Writing the predictions first is excellent. But a Git commit date is set by the author's own computer and can be modified.

**Fix:** use a date given by someone else. Deposit the document on OSF or Zenodo before the main experiments, or email it to your supervisor. It should contain the six hypotheses, their numeric criteria (chunk 03) and the *one* main comparison (chunk 05).

## Pitfalls to add

### 6. Defective image in the calibration set ❌ 🧪

Section 2 says the target images are "normales non annotées". So nobody has checked them. One hidden defect raises the threshold (simulated detector with AUROC 0.96):

| Calibration | Defects hidden inside | FPR | Recall |
|---|---|---|---|
| n = 20, α = 5 % | 0 | 4.8 % | **72 %** |
| | 1 | 1.4 % | **45 %** |
| | 2 | 0.6 % | 32 % |
| n = 50, α = 10 % | 0 | 9.8 % | **87 %** |
| | 1 | 8.3 % | 85 % |
| | 2 | 6.7 % | 82 % |

- **This failure is silent:** the FPR gets *better* while the method misses defects.
- **It is likely:** with 1 % of defects in production, 20 unchecked images contain at least one defect in 18 % of cases. With 5 % of defects, it is 64 %.
- **Fix:** require a human check of the calibration images (20 images take a few minutes), and prefer n = 50 with α = 10 %. Test the contamination in an ablation.

### 7. A shift that hides the defect ❌

A very strong darkening or contrast loss can erase the defect from the image. No method can then find it, and the AUROC loss is not a failure of the features. Check a few defects by eye at the highest severity and remove unrealistic levels.

### 8. Implementation differences ❌

The backbone weights, the image size, the crop and the coreset all change PatchCore's result. A crop can even remove defects near the border. Use the *same* implementation and preprocessing for all variants, and list them in the report.

### 9. An unfair baseline ❌

If you tune B2 + B3 for weeks and leave the baselines at their defaults, the comparison is biased. Give every method the same tuning effort, on VisA only.

## Corrected text (ready to paste)

> • **Fuite de données** : images normales cibles prises dans le test ; seuil réglé sur le test ; coreset construit après mélange des découpages ; normalisation des scores sur l'ensemble du test ; même scène présente dans deux groupes sous des éclairages différents ; mêmes images utilisées pour B2 et B3. Les réglages par défaut des bibliothèques sont vérifiés (par exemple, anomalib peut utiliser le test comme validation) et tous les seuils sont calculés par notre code à partir des scores bruts.
>
> • **Hypothèse d'échangeabilité de B3** : la garantie conforme suppose que les images de calibration et de test sont échangeables. C'est une moyenne sur les jeux de calibration possibles : elle ne garantit pas le FPR d'un jeu donné, ni un FPR conditionnel à chaque image, ni le cas d'un éclairage qui continue de dériver. Nous mesurons la dégradation du FPR en fonction de la dérive après calibration.
>
> • **Contamination de la calibration** : une image défectueuse parmi les images de calibration élève le seuil et réduit fortement le rappel sans dégrader le FPR. Les images de calibration sont vérifiées par un humain et l'effet d'une contamination est testé.
>
> • **Comparaison à budget égal** : même nombre de patchs dans la banque, mêmes images cibles et même effort de réglage pour toutes les méthodes, y compris les références simples.
>
> • **Décalages irréalistes** : les niveaux de sévérité qui effacent visuellement les défauts sont exclus.
>
> • **Sélection de résultats** : rapporter toutes les catégories, toutes les configurations testées et le coût sur images non décalées.
>
> • **Hypothèse jamais falsifiée** : les prédictions, leurs critères chiffrés et la comparaison principale sont déposés avant les expériences sur une plateforme qui fournit une date indépendante (OSF ou Zenodo).
>
> • **Implémentation** : même backbone, même résolution, même prétraitement et mêmes versions de bibliothèques pour toutes les variantes de PatchCore.

## Coverage

The papers and documentation came to me as automatic summaries or search excerpts, so check an exact statement at the source before you quote it. The anomalib default is documented for version 1; I did not run the library. My simulations assume bell-shaped scores, so real numbers will differ, but the direction will not.
