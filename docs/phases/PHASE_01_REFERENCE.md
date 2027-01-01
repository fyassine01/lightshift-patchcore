# Phase 1 : PatchCore de référence

**But.** Vérifier que notre PatchCore donne les mêmes résultats que celui des auteurs.

**État.** Exécutée le 29 décembre 2026 sur de vraies images MVTec AD, graine 0.

| Catégorie | AUROC attendue | AUROC mesurée | Écart |
|---|---:|---:|---:|
| `screw` | 96,4 | 95,31 | **−1,09** |
| `pill` | 97,0 | 97,41 | +0,41 |
| `capsule` | 98,0 | 97,69 | −0,31 |

**À lire avec prudence.** Le sujet demande ± 1 point par catégorie : `screw` ne le respecte pas. La règle interne du projet
(± 2 par catégorie, ± 1 en moyenne) est respectée. C'est à l'encadrant de dire laquelle compte.

**Ce qui manque.** La décision écrite de l'encadrant.

**Fichiers.** `src/lightshift/patchcore.py`, `experiments/reproduce_patchcore.py`,
[gate.json](../../results/reproduction/gate.json), [rapport](../MILESTONE2_FINAL_REPORT.md),
[diagnostic de `screw`](../archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md).
