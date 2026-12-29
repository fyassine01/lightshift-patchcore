# Chunk 08 of 10: Section 7, "Calendrier (14 semaines)" (pages 3 and 4)

**Verdict: the order of the work is logical and the GO/NO-GO points are a very good idea. But required work is missing from the calendar, week 12 is impossible, and two of the three GO/NO-GO criteria are too vague.**

1. ❌ **Missing work:** Reverse Distillation or EfficientAD, the literature method and VisA appear in Section 4 but nowhere in the calendar.
2. ❌ **Week 12 is overloaded:** API, application, Docker, CI, guide *and* reproduction by another team.
3. ❌ **GO/NO-GO 2 can pass by luck** in almost 9 cases out of 10.
4. ❌ **No spare week.** Any delay goes directly into the writing.
5. ⚠️ **CI in week 12 is too late.** It must exist from week 1.

Legend: ✅ confirmed · ⚠️ incomplete · ❌ must change · 🧪 my own calculation

## Week by week

| Weeks | Content in the PDF | Status | Comment |
|---|---|---|---|
| 1–2 | Reading, targeted review, hypotheses | ⚠️ | Add the 2026 papers: SPARC, Choi, Efe & Temizel, ShiftBench. Add the practical checks: server limit, lighting labels, M2AD licence and download (chunk 04). |
| 3–4 | Data pipeline, shift generator, vanilla PatchCore | ✅ | Realistic. See GO/NO-GO 1. |
| 5 | Pilot: measure the degradation | ⚠️ | "Dégradation réelle établie" has no number. Include *real* lighting too: on MVTec AD 2 the drop is only [2.8 points](https://doi.org/10.48550/arXiv.2503.21622). |
| 6–7 | B2, B3, coverage tests | ✅ | B3 is quick: the code is in chunk 07. Use the time saved for the simple baselines (chunk 05). |
| 8 | B1, equal-budget comparison | ⚠️ | One week is short, because B1 also needs "leave one family out". |
| 9–10 | Full experiments, ablations, statistics | ⚠️ | Feasible with a GPU *if* raw scores are saved. The external methods must be ready before week 9. |
| 11 | MVTec AD 2 server, failure analysis, B4 | ❌ | Not enough submissions in one week at 2 per week (chunk 04). B4 cannot start this late: remove it from the calendar. |
| 12 | API, application, Docker, CI, guide, GO/NO-GO 3 | ❌ | Six tasks in one week. If the reproduction fails, there is no time to fix it. |
| 13–14 | Writing, defence, public repository | ⚠️ | Too late to *start* writing 8 pages. Begin the method section in week 9. |

**Total: 14 weeks ✅.** The numbering has no gap or overlap.

## The three GO/NO-GO points

### GO/NO-GO 1: "3 catégories à ± 1 point des valeurs publiées" ⚠️

Good criterion, but the choice of categories decides the result. Published image AUROC ([Roth et al. 2022](https://doi.org/10.1109/CVPR52688.2022.01392), Table S1):

| Category | 25 % | 10 % | 1 % | Useful for this check? |
|---|---|---|---|---|
| Bottle, Hazelnut, Leather | 100 | 100 | 100 | **No**: almost any correct code gets 100 |
| Screw | 98.1 | 97.0 | 96.4 | **Yes** |
| Pill | 96.6 | 96.0 | 97.0 | **Yes** |
| Capsule | 98.1 | 97.8 | 98.0 | **Yes** |
| Grid | 98.2 | 97.9 | 98.6 | Yes |

- **Fix the coreset size.** *Screw* changes by 1.7 points between 25 % and 1 %, more than your tolerance.
- **Use the same image size:** resize to 256, centre crop to 224, as in the paper.
- **± 1 point can be too strict for one category.** The [benchmark page of the authors' code](https://www.mintlify.com/amazon-science/patchcore-inspection/models/performance-benchmarks) lists 97.7 for *pill*, already 1.1 points above the paper's 25 % value.
- **Better criterion:** mean of the 3 categories within ± 1 point, and each one within ± 2.

### GO/NO-GO 2: "au moins une brique améliore la métrique cible" ❌ 🧪

- "La métrique cible" is not defined.
- With several variants, one will look better by pure luck. I simulated 7 variants with **no real effect**: at least one improves the average in **89 %** of cases.
- **Fix:** choose one main variant in advance and require a gain on at least 9 of the 12 VisA categories. The chance of passing by luck falls to about **7 %**.

### GO/NO-GO 3: "reproduction par une équipe paire" ⚠️

Excellent and rare in student projects. Three details are missing:
- **Who?** Find the team in week 1 and offer to do the same for them.
- **What?** One table, not the whole project. They need no GPU if you give them the raw scores.
- **Success criterion:** same values within ± 0.5 point, in less than half a day, with only the guide.

## Improved calendar

Same 14 weeks, same three GO/NO-GO points. A, B and C are the roles of Section 8.

| Week | A: data, metrics | B: methods | C: software | Checkpoint |
|---|---|---|---|---|
| 1 | Downloads, licences, server account and limit, lighting labels | Reading: PatchCore, SPARC, Choi, Efe & Temizel | Repository, CI, MLflow, fixed environment | Peer team found |
| 2 | Four disjoint groups, split by scene | Hypotheses v1 with numeric criteria | `conformal.py` and tests | Plan approved by the supervisor |
| 3 | Shift generator (seeds, parameters) | Vanilla PatchCore | Run script, raw scores saved | |
| 4 | Metrics and tests | Reproduction; RD from an existing implementation | Leakage tests | **GO/NO-GO 1** |
| 5 | Pilot: synthetic + real lighting | Pilot: QR1, QR2 | Automatic tables | Real drop measured. **Hypotheses frozen and deposited** |
| 6 | VisA development set | B2 (a, b, c, mixed) | Baselines T1, T2 | |
| 7 | Calibration draws for B3 | B2 + B3, B1 | Baselines T3, T4 | Coverage tests pass |
| 8 | Comparison on VisA | B1 at equal budget, ADShift | First server submissions | **GO/NO-GO 2. Hyperparameters frozen** |
| 9 | MVTec AD + shifts | M2AD | Submissions; `/predict`, `/calibrate` | *Start writing: method, data* |
| 10 | Curve in n, statistics | Ablations | Submissions; Docker | Tables with confidence intervals |
| 11 | Failure analysis | Failure analysis | One-page application, guide | Results frozen |
| 12 | Spare time, corrections | Spare time, corrections | Help for the peer team | **GO/NO-GO 3** |
| 13 | Writing: results | Writing: discussion, limits | Repository cleaned | Full draft to the supervisor |
| 14 | Corrections, defence | Corrections, defence | Demo, defence | Report and defence |

**What changed:**
- CI moves from week 12 to week 1.
- Server submissions are spread over weeks 8 to 10, which allows about 6 at 2 per week.
- The simple baselines, RD, ADShift, VisA and M2AD now have a place.
- Week 12 is mostly spare time.
- B4 is removed. It becomes "future work".

**If you are late, cut in this order:** web application, then ADShift, then B2c, then the 25 % coreset ablation. **Never cut:** the simple baselines, the statistics, week 12.

## Publication dates

| Target | Date | Realistic after 14 weeks? |
|---|---|---|
| [ICCV 2027, main conference](https://iccv.thecvf.com/Conferences/2027/CallForPapers) | Submission 11 March 2027 | No |
| CVPR 2027 workshops (VAND, if there is a 2027 edition) | [Conference 20 to 25 June 2027](https://mldeadlines.com/conference/cvpr-2027/); paper deadline not found | Probably too early |
| BMVC 2027 | [About 29 May 2027, estimated, not official](https://awsaf49.github.io/paperrush/) | Only if you start in January |
| [ICCV 2027 workshops](https://iccv.thecvf.com/Conferences/2027/CallForWorkshops) | Workshops 3 and 4 October 2027; list of workshops decided on 24 March | **Best target** |

**Important for your topic:** the industrial track of [VAND 4.0 at CVPR 2026](https://arxiv.org/abs/2605.14808) was already about lighting changes on MVTec AD 2. Read its best solutions in week 1. This confirms that the topic is relevant, and that competition is strong.

## Corrected text (ready to paste)

| Sem. | Contenu | Point de contrôle |
|---|---|---|
| 1–2 | Lecture et revue ciblée (y compris travaux 2026), énoncé des hypothèses ; vérification du quota du serveur, des licences et des étiquettes d'éclairage ; dépôt, CI et suivi MLflow ; tests de la calibration conforme | Hypothèses et plan validés par l'encadrant ; équipe paire identifiée |
| 3–4 | Pipeline de données et séparation par scène, générateur de décalages, reproduction de PatchCore vanilla et de Reverse Distillation | GO/NO-GO 1 : PatchCore reproduit sur screw, pill et capsule, à configuration identique : moyenne à ± 1 point, chaque catégorie à ± 2 points |
| 5 | Étude pilote sur décalages synthétiques et éclairages réels (QR1, QR2) | Baisse d'au moins 3 points d'AUROC ou FPR au moins doublé sur un éclairage réel ; sinon reformuler la QR. Hypothèses figées et déposées |
| 6–7 | Implémenter B2, B3, B1 et les références simples, tests de couverture | Briques fonctionnelles et testées |
| 8 | Comparaison à budget égal sur VisA, méthode d'adaptation de la littérature, premières soumissions au serveur | GO/NO-GO 2 : la variante principale, choisie à l'avance, améliore la métrique principale sur au moins 9 des 12 catégories de VisA ; sinon basculer vers l'étude diagnostique. Hyperparamètres figés |
| 9–10 | Expériences complètes (MVTec AD décalé, M2AD, MVTec AD 2), ablations, courbe en n, statistiques ; API et Docker ; début de la rédaction | Tableaux avec IC |
| 11 | Analyse d'échecs, application web minimale, guide de reproductibilité | Résultats figés |
| 12 | Reproduction par l'équipe paire, marge pour corrections | GO/NO-GO 3 : un tableau reproduit à ± 0,5 point avec le seul guide |
| 13–14 | Fin de la rédaction, soutenance, dépôt public (si licences et encadrement le permettent) | Rapport + défense |

The thresholds "3 points", "9 of 12" and "± 0.5" are my proposals. Validate them with your supervisor.

## Coverage

The papers and conference pages came to me as automatic summaries or search excerpts, so check the dates on the official sites before you plan around them. I found no official page for a 2027 edition of VAND. The task durations are my judgement, not measured data.
