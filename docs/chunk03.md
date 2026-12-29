# Chunk 03: Section 3, "Questions de recherche et hypothèses" (pages 1 and 2)

**Verdict: the six questions are good. The hypotheses are not yet testable as written, and three contradict other parts of the PDF or published results.**

1. ❌ **QR2:** F1 cannot "s'effondre" on MVTec AD when scores inflate. It cannot drop below about 0.84 on the full test set.
2. ❌ **QR3 and QR5:** "B1 gonfle la banque" contradicts Section 2, which fixes a constant coreset budget.
3. ❌ **QR4:** 5 images are not enough for B3 at α = 5 %, and n = 20 or 50 is not available on MVTec AD 2.
4. ⚠️ **QR3:** a 2026 paper already tested B2-type methods on PatchCore, and they mostly did *not* restore ranking.
5. ⚠️ **All:** the PDF announces "seuils numériques", but almost none are given.

Legend: ✅ confirmed · ⚠️ needs rewording · ❌ wrong or contradictory · 🧪 checked by my own calculation

## Introductory sentence

> « Les seuils numériques ci-dessous sont des propositions à ajuster après une étude pilote (semaine 5) »

| Point | Status | Comment |
|---|---|---|
| Pilot in week 5 | ✅ | Matches the calendar in Section 7. |
| "Seuils numériques ci-dessous" | ❌ | The table says "fortement", "peu", "s'effondre", "négligeable". The only number is "≈ 5–20" images. |
| Adjusting thresholds after the pilot | ⚠️ | Risky: Section 5 asks for predictions written *before* the experiments. Run the pilot on categories kept out of the final analysis, then freeze and timestamp the thresholds. |

## Question by question

### QR1. Where does the degradation come from? ⚠️

- **Correlation will look strong even if drift explains nothing** 🧪. Severity raises the drift *and* lowers the performance. I simulated data where the two have no other link: the pooled Spearman correlation is still 0.76. At fixed severity it is 0.
- **Few points.** 5 shifts × 3 to 5 severities gives 15 to 25 points per category. A measured ρ of 0.8 then has a 95 % interval of about 0.47 to 0.93 (15 points) or 0.58 to 0.91 (25 points).
- **Correlation does not show the cause.** The real causal test is B2: if you correct the statistics, does performance come back?
- **"Dérive" is not defined.** Give a formula, for example the average over channels of |μ_target − μ_source| / σ_source, per layer.
- **Fix:** compute ρ *within each severity level* and per category, then average.

### QR2. Ranking vs calibration? ❌ for F1

- **F1 has a high floor on MVTec AD** 🧪. The test set has [467 normal and 1,258 defective images](https://arxiv.org/abs/2203.14506). If the threshold flags *every* image, F1 is still 2×1258/(1725+1258) = **0.84**, while FPR is 100 %. F1 would hide the failure you want to show.
- **"L'AUROC baisse peu" depends on the shift.** On MVTec AD, PatchCore loses 6.9 points under brightness but 37.9 under contrast at the highest severity ([RoDA](https://doi.org/10.48550/arXiv.2503.14910)). On real lighting changes (M2AD), PatchCore-type detectors go from 71.8 % to 57.0 % ([Choi 2026](https://arxiv.org/abs/2612.09701)).
- **"Écart AUROC / F1" compares two different units.** Use one metric for both parts, with balanced accuracy (BA):
  - calibration loss = BA(shifted, oracle threshold) − BA(shifted, source threshold)
  - ranking loss = BA(reference, oracle threshold) − BA(shifted, oracle threshold)
- The oracle threshold uses test labels. Say clearly that it is a diagnostic tool, never a method.

### QR3. Which brick helps what? ⚠️

- **"B3 restaure surtout la calibration" is true by construction.** B3 only moves the threshold, so AUROC cannot change at all. This is not a hypothesis. The real question is whether B3 keeps an acceptable *recall*.
- **"B2 restaure surtout le ranking" is doubtful.** [SPARC](https://doi.org/10.48550/arXiv.2608.18585) tested close variants on PatchCore with 8 normal target images (change in image AUROC, points):

| Method | MVTec AD 2 | AeBAD-S |
|---|---|---|
| CORAL few-shot (close to B2c) | −3.1 | +2.6 |
| BatchNorm, target images only (real AdaBN idea) | −1.3 | −9.3 |
| BatchNorm, source and target mixed | +1.8 | +2.4 |
| SPARC (their method) | +14.8 | +2.2 |

- **Consequences:** add a *mixed* source and target variant to B2, and add SPARC as a baseline.
- **B2 should also help calibration**, because it brings scores back towards the source range. The hypothesis ignores this.
- **"B1 gonfle la banque" is false at constant budget.** The real risk is that augmented patches replace useful normal patches.
- **Ablation size** 🧪: B1 (yes/no) × B2 (none, a, b, c) × B3 (yes/no) = 16 combinations. Only 8 need new scores, since B3 only changes the threshold.

### QR4. How many target images? ❌

- **B3 has a hard minimum** 🧪: 19 images at α = 5 %, 9 at α = 10 %. So n = 0, 1 and 5 give no valid threshold, and "≈ 5–20 suffisent" is wrong for B3.
- **"La variance explose en dessous" is not quite right.** Below the minimum the threshold does not exist. Above it, the spread falls slowly (α = 10 %):

| n | Mean FPR | Standard deviation | 95th percentile |
|---|---|---|---|
| 9 | 10.0 % | 9.0 % | 28.3 % |
| 20 | 9.5 % | 6.3 % | 21.6 % |
| 50 | 9.8 % | 4.1 % | 17.4 % |
| 100 | 9.9 % | 3.0 % | 15.2 % |

- **For B2, more images clearly help in the closest study:** SPARC's gain on MVTec AD 2 is +3.5, +7.8 and +14.8 points with 2, 4 and 8 images.
- **The images may not exist:**
  - MVTec AD 2: the public test set has at most 12 normal images per lighting condition ([Choi 2026](https://arxiv.org/abs/2612.09701)). So n = 20 and 50 are impossible there.
  - MVTec AD: *toothbrush* has only [60 training images](https://arxiv.org/abs/2511.20270). Keeping 50 aside leaves 10 to build the bank.
- **Fix:** use separate grids. B2: n ∈ {0, 1, 2, 5, 10, 20}. B3: n ∈ {9, 19, 30, 50} with α = 10 %, and α = 5 % from n = 19. Repeat each n over at least 20 random draws.

### QR5. What cost? ✅ for B2 and B3, ❌ for B1

Measured on 2 CPU cores, one 224 px image, bank of 16,000 patches 🧪:

| Step | Median | 95th percentile |
|---|---|---|
| WideResNet-50 features | 86 ms | 89 ms |
| Nearest-neighbour search | 197 ms | 206 ms |
| B2a (mean and standard deviation) | 0.7 ms | 0.8 ms |
| B2b (per image) | 4.1 ms | 4.2 ms |
| B2c (covariance) | 10.5 ms | 11.1 ms |

- B2 adds at most about 4 % of the total. B3 is one comparison. "Négligeable" is right on CPU; I did not measure on GPU.
- At constant budget, B1 adds **no** inference cost. Its cost is offline: feature extraction and coreset construction on more images. Report bank *construction* time too.

### QR6. What limits? ⚠️

- **Perspective:** plausible. PatchCore falls from 75.2 to 60.1 AUROC under a view change on [AeBAD-S](https://arxiv.org/abs/2304.02216).
- **Blur:** uncertain. Blur also changes channel statistics, so B2 may help. In image classification, adapting BatchNorm statistics lowers the average error over corruptions that include blur from 76.7 to 62.2 ([Schneider et al. 2020](https://arxiv.org/abs/2006.16971)). I found no blur-only figure.
- **Logical anomalies:** not a limit caused by lighting. PatchCore is already weak on them *without* any shift: 75.4 AUROC ([Efe & Temizel 2026](https://doi.org/10.48550/arXiv.2610.18295)).
- **Missing data:** testing logical anomalies needs MVTec LOCO AD, which Section 4 does not list. Add it or remove this part.
- **"Les méthodes échouent" needs a criterion**, for example "recover less than 20 % of the lost AUROC".

### "Résultat attendu, même négatif" ✅ with a caution

A diagnostic study is still useful. But 2026 papers already cover parts of it, so its value depends on what is new: PatchCore, conformal threshold and *real* lighting together.

## Corrected table (ready to paste)

The numeric thresholds are my proposals. Validate them with your supervisor, then freeze them.

| Question | Hypothèse (à falsifier) | Mesure |
|---|---|---|
| QR1. D'où vient la dégradation ? | À sévérité fixée, la dérive des statistiques de canal reste corrélée à la chute d'AUROC et d'AU-PRO (ρ moyen ≥ 0,5), et la corriger (B2) réduit cette chute | ρ de Spearman par niveau de sévérité, par couche et par catégorie, avec IC bootstrap ; effet de B2 |
| QR2. Ranking vs calibration ? | Au moins 50 % de la perte d'exactitude équilibrée vient du seuil, pour les décalages de luminosité et de gamma | Perte de calibration et perte de classement en exactitude équilibrée (seuil source vs seuil oracle) ; FPR et rappel ; AUROC par éclairage |
| QR3. Quelle brique aide quoi ? | B2 récupère au moins 30 % de l'AUROC perdu ; B3 ramène le FPR moyen à α ou moins avec une perte de rappel ≤ 10 points ; B1 réduit la chute d'AUROC à budget de banque égal | Plan complet B1 × B2 × B3 (16 combinaisons), y compris sur images non décalées |
| QR4. Combien d'images cibles faut-il ? | B2 atteint 90 % de son gain maximal avec 10 images ; B3 exige au moins 9 images (α = 10 %) ou 19 (α = 5 %) | Courbes séparées : B2 avec n ∈ {0, 1, 2, 5, 10, 20} ; B3 avec n ∈ {9, 19, 30, 50} ; au moins 20 tirages par n |
| QR5. Quel coût ? | B2 et B3 ajoutent moins de 5 % de latence p95 ; à budget constant, B1 n'ajoute aucun coût d'inférence mais allonge la construction de la banque | Latence p95 CPU/GPU, taille et temps de construction de la banque |
| QR6. Quelles limites ? | Sous changement de perspective, B2 + B3 récupère moins de 20 % de l'AUROC perdu ; l'effet sous flou est une question ouverte | Suite de corruptions étendue, analyse d'échecs ; MVTec LOCO AD si les anomalies logiques sont conservées |

## Coverage

The papers came to me as an automatic summary of their text, so check an exact number against the paper before you reuse it. The "at most 12 normal images" figure and the MVTec AD image counts come from search excerpts of the papers that I link. The timings are from one small cloud machine and will differ on yours.
