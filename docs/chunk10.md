# Chunk 10 of 10: Section 9, references and administrative points (pages 4 and 5)

**Verdict: the honest tone about novelty is excellent. But the novelty itself has shrunk a lot in 2026, so the positioning must change. All eight references are real; one has the wrong year and three need more precise details.**

1. ❌ **Contribution 2 (alignment + conformal threshold) is no longer clearly new.** Very close work exists since August 2026.
2. ❌ **Contribution 1 (ranking vs calibration) is already published** for PatchCore, on another dataset.
3. ✅ **One gap is still open**, as far as I found: a guaranteed false-alarm rate under *real* lighting changes, together with recall.
4. ❌ **MVTec-C is from 2024**, not 2022.

Legend: ✅ confirmed · ⚠️ to make precise · ❌ must change

## The four contributions

| # | Contribution in the PDF | Status | Closest existing work |
|---|---|---|---|
| 1 | Diagnosis separating calibration drift and ranking loss | ❌ | [Efe & Temizel, October 2026](https://doi.org/10.48550/arXiv.2610.18295): this exact separation, with PatchCore, but on synthetic brightness and zoom changes (MVTec LOCO). |
| 2 | Light method: alignment + conformal threshold | ⚠️ | Each half exists. Features: SPARC, Renormaly. Threshold: Choi, Deng, and a public project (next table). I found no paper that combines both under real lighting. |
| 3 | Sensitivity to the number of target images | ⚠️ | Partly covered: SPARC (2, 4, 8 images) and Renormaly (0, 1, 2, 4), but for AUROC only, never for the false-alarm rate. |
| 4 | Reproducible protocol, open repository | ✅ | Useful, but it is a quality, not a scientific contribution. |

### Works that your jury may know

| Work | What it does | What it does *not* do |
|---|---|---|
| [SPARC, Aug. 2026](https://doi.org/10.48550/arXiv.2608.18585) | Corrects features with at most 8 target images, PatchCore, MVTec AD 2 | No threshold, no false-alarm rate |
| [Renormaly, Aug. 2026](https://arxiv.org/abs/2608.29112) | Shows that adding target normal images to the bank recovers **at least 80 %** of the lost AUROC | No threshold selection, no M2AD |
| [Deng, Aug. 2026](https://arxiv.org/abs/2608.15090) (not read in full) | Threshold with a statistical guarantee on false alarms for industrial inspection | From its abstract, no lighting change |
| [Choi, Dec. 2026](https://arxiv.org/abs/2612.09701) | Recalibrates the threshold under *real* lighting changes, PatchCore-type detectors, M2AD | Not conformal; false alarms stay at 23 % for a 5 % target |
| [CertDefect, Dec. 2026](https://arxiv.org/abs/2612.08863) | Rank-based guarantee on false alarms per shift | No lighting change, no PatchCore |
| [anomaly-calibration, GitHub](https://github.com/shayansalehi1381/anomaly-calibration) | **Conformal threshold + PatchCore + shifts + recalibration**, on VisA | Synthetic shifts only, no feature alignment, not a paper |

**The GitHub project is your B3**, on synthetic shifts. It reports that recalibration brings false alarms back to about 4.5 % for a 5 % target, but that detection falls to between 6 % and 28 % at the strongest level. This confirms the warning of chunks 02 and 03: **B3 alone fixes the alarms, not the detection.**

**Renormaly confirms the warning of chunk 05:** adding target images to the bank (baseline T2) is very strong. It is now the baseline to beat.

## A new positioning

Your project asks: "does B2 + B3 help?" A sharper question, which I did not find in any of these works:

> **You have only n checked normal images under the new lighting. How should you share them between correcting the detector and calibrating the threshold, to keep false alarms under α and detect as many defects as possible?**

Why this question works:
- It is **practical**: every factory has this problem.
- It is **a real trade-off**: images used for the correction cannot calibrate the threshold (chunk 02), and B3 needs at least 19 images at α = 5 %.
- It **reuses all your work**: B2, B3, T1, T2, the curve in n.
- It is **useful whatever the result**, and it is measured on real lighting (M2AD).

**A small addition that makes it stronger:** also test a threshold that holds for *your* calibration set, with 95 % confidence, and not only on average (a "tolerance limit"). It needs more images: at least **59** for α = 5 % and **29** for α = 10 %. The GitHub project above finds that the average guarantee is exceeded in 29 to 43 % of cases, against 8.5 to 10 % with this limit.

## "Honnêteté sur la nouveauté"

| Statement | Status | Comment |
|---|---|---|
| AdaBN and conformal prediction have existed for a long time | ✅ | Correct. |
| The contribution is their combination and analysis | ⚠️ | Still possible, but only with *real* lighting and recall. |
| "détection d'anomalies industrielles few-shot" | ⚠️ | Misleading. In this field, "few-shot" usually means few *training* images. You have a full source bank and few *target* images: write "adaptation avec peu d'images cibles". |
| Other test-time adaptation works must be compared | ✅ | Now essential: see the table above. |

## Publication targets

| Target in the PDF | Status | Comment |
|---|---|---|
| Industrial vision workshops (VAND type) | ✅ | Best fit. Dates in chunk 08. |
| Reproducibility tracks | ✅ | The [ML Reproducibility Challenge](https://reproml.org/) became an official NeurIPS track in 2026. The paper must first be accepted by the journal TMLR. The 2026 edition is closed, and I found no dates for 2027. |
| Industrial conferences | ⚠️ | Name one or two with your supervisor. |

## References, checked one by one

| Reference in the PDF | Status | Correct entry |
|---|---|---|
| Roth et al., PatchCore (CVPR 2022) | ✅ | Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022, pp. 14298–14308. [DOI](https://doi.org/10.1109/CVPR52688.2022.01392) |
| Heckler-Kram et al., MVTec AD 2 (IJCV, 2026) | ✅ | "The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection", IJCV 134(4), article 175, 2026. [DOI](https://doi.org/10.1007/s11263-026-02743-0) |
| MVTec-C (J. Univ. Sci. Technol. China, 2022) | ❌ | **Year 2024.** Wang, Zhai, Cao, "Robustness benchmark for unsupervised anomaly detection models", JUSTC 54(1), 0103, 2024. The "2022" comes from the DOI number. [DOI](https://doi.org/10.52396/JUSTC-2022-0165) |
| "Robust Distribution Alignment…" (arXiv 2503.14910) | ✅ | Add the authors: Liao, Xu, Su, Tu, Liu, Tao, Yang, 2025. [arXiv](https://doi.org/10.48550/arXiv.2503.14910) |
| Li et al., AdaBN (2016) | ⚠️ | 2016 is the arXiv version, "Revisiting Batch Normalization For Practical Domain Adaptation". Published version: "Adaptive Batch Normalization for practical domain adaptation", Pattern Recognition 80, pp. 109–117, **2018**. [DOI](https://doi.org/10.1016/j.patcog.2018.03.005) |
| Sun et al., Deep CORAL (2016) | ⚠️ | Only two authors: **Sun & Saenko**, ECCV 2016 Workshops, pp. 443–450. [DOI](https://doi.org/10.1007/978-3-319-49409-8_35). For B2c, cite the original CORAL instead: Sun, Feng, Saenko, AAAI 2016. [DOI](https://doi.org/10.1609/aaai.v30i1.10306) |
| Angelopoulos & Bates, introduction | ⚠️ | "Conformal Prediction: A Gentle Introduction", Foundations and Trends in Machine Learning 16(4), pp. 494–591, 2023. [DOI](https://doi.org/10.1561/2200000101) |
| Bates et al., conformal p-values | ✅ | "Testing for outliers with conformal p-values", Annals of Statistics 51(1), pp. 149–178, 2023. [DOI](https://doi.org/10.1214/22-aos2244) |

### References to add

| Topic | Reference |
|---|---|
| Real lighting dataset | M2AD: Cao et al., [arXiv 2505.10996](https://arxiv.org/abs/2505.10996), 2025 |
| Lighting robustness of PatchCore | AeBAD: Zhang et al., [arXiv 2304.02216](https://arxiv.org/abs/2304.02216), 2023 |
| Shift benchmark | ShiftBench: Nouri et al., [arXiv 2612.00491](https://arxiv.org/abs/2612.00491), 2026 |
| Compared method | ADShift: Cao, Zhu, Pang, [ICCV 2023](https://doi.org/10.1109/iccv51070.2023.00599) |
| Direct competitors | SPARC, Renormaly, Deng, Choi, Efe & Temizel, CertDefect (links above) |
| MVTec AD | Bergmann et al., [IJCV, 2021](https://doi.org/10.1007/s11263-020-01400-4) |

## Administrative points

| Point in the PDF | Status | Comment |
|---|---|---|
| MVTec licences, non-commercial | ✅ | CC BY-NC-SA 4.0 for MVTec AD and MVTec AD 2. If a company takes part or reuses the results, ask MVTec first: their page invites you to do so. |
| *Not in the PDF:* other licences | ❌ missing | VisA: CC BY 4.0. M2AD: ask the authors. Also note the licence of the pretrained weights and of each code you reuse. |
| Intellectual property and co-signature | ✅ | Right to settle it *before* starting. Put it in writing: author order, who owns the code, who may publish, and what happens if a member leaves. |
| *Not in the PDF:* licence of your repository | ❌ missing | Choose one (MIT or Apache 2.0 are common) after checking it is compatible with the code you reuse. |

I am not a lawyer: have your school confirm these points.

## Corrected text (ready to paste)

> **Contributions visées, à valider par une veille continue :**
> 1. Une étude de la répartition d'un petit nombre d'images normales cibles entre la correction du détecteur (alignement de statistiques, enrichissement de la banque) et la calibration du seuil, sous éclairages réels.
> 2. Une évaluation conjointe du taux de fausses alarmes garanti et du rappel pour PatchCore sous changement d'éclairage, avec garantie moyenne (seuil conforme) et garantie à 95 % de confiance (limite de tolérance).
> 3. Une mesure de la part de la dérive de calibration et de la perte de classement sous éclairages réels, en complément des travaux existants sur décalages synthétiques.
> 4. Un protocole sans fuite de données et un dépôt ouvert.
>
> **Honnêteté sur la nouveauté.** L'alignement de statistiques et la prédiction conforme existent depuis longtemps. En 2026, plusieurs travaux ont traité séparément la correction des caractéristiques avec peu d'images cibles (SPARC, Renormaly), la recalibration du seuil sous changement d'éclairage (Choi) et la garantie du taux de fausses alarmes (Deng, CertDefect). L'apport éventuel est leur étude conjointe, à budget d'images cibles fixé et sous éclairages réels. L'enrichissement de la banque avec des images cibles est la référence principale à dépasser.
>
> **Cibles réalistes** : workshops de vision industrielle (type VAND), revue TMLR et Machine Learning Reproducibility Challenge.
>
> **Points administratifs** : licences CC BY-NC-SA 4.0 (MVTec AD, MVTec AD 2), CC BY 4.0 (VisA), licence de M2AD à confirmer auprès des auteurs ; licences des poids et des codes réutilisés ; propriété intellectuelle, ordre des auteurs et droit de publication fixés par écrit avec l'établissement avant de démarrer.

## Final checklist: the 10 corrections that matter most

| # | Correction | Chunk |
|---|---|---|
| 1 | B3 formula: "plus **petit** score", with at least 19 images at α = 5 % | 02 |
| 2 | Separate target images for B2 and for B3 | 02 |
| 3 | Add the baselines "bank rebuilt" and "bank enriched" with target images | 05 |
| 4 | Use M2AD for real lighting; MVTec AD 2 server only for methods that need no lighting label | 04 |
| 5 | Report FPR **and** recall; F1 only as a secondary metric | 03, 05 |
| 6 | Never test B1 on a shift family present in its bank | 05 |
| 7 | Compute thresholds in your own code, from raw scores | 06 |
| 8 | Remove "choisir des catégories sensibles ; durcir les décalages" | 09 |
| 9 | Put the missing work and one spare week in the calendar | 08 |
| 10 | Change the positioning: how to share n target images | 10 |

## Coverage

Every reference above that has a DOI or an arXiv number was checked against Crossref, arXiv or its publisher's page. The content of the papers came to me as automatic summaries, and I know Deng's paper only from its abstract. "I did not find it" does not prove that it does not exist: repeat the search before you submit, because two of these works (Choi and CertDefect) appeared this month.
