# Phase 2 : changements d'éclairage simulés (QR1, QR2)

**But.** Mesurer ce que PatchCore perd quand la lumière change, et comprendre pourquoi.

**État.** Étude exploratoire faite sur 4 objets VisA. Le pilote officiel reste bloqué (D16, D19).

| Mesure, PatchCore seul | Référence | 15 éclairages modifiés |
|---|---:|---:|
| Fausses alarmes | 13,5 % | 66,8 % |
| Défauts trouvés | 87,9 % | 96,9 % |
| AUROC | 0,957 | 0,931 |

- **QR2.** Le seuil explique l'essentiel de la perte : 0,234 d'exactitude équilibrée, contre 0,024 pour le classement.
- **QR1.** La dérive des caractéristiques suit bien la hausse des fausses alarmes (Spearman de 0,79 à 0,94), mais mal la baisse
  d'AUROC (−0,02 à 0,71).

**Ce qui manque.** Le pilote officiel : 4 autres objets, 5 graines.

**Fichiers.** `src/lightshift/shifts.py`, `src/lightshift/pilot/`, `experiments/visa_exploratory.py`,
[rapport](../RAPPORT_VISA_EXPLORATOIRE.md), [plan du pilote](../MILESTONE3_PILOT_PLAN.md).
