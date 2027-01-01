# Phase 5 : B1 et ablations

**But.** Tester une banque enrichie avec d'autres éclairages, puis mesurer l'effet de chaque choix technique.

**B1, exploratoire.** La banque a la même taille que celle de PatchCore et ne contient jamais la famille d'éclairage testée.

| 15 éclairages modifiés | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| B1 sans B3 | 48,2 % | 94,6 % |
| B1 + B3 | 9,7 % | 82,0 % |
| B1 + B2b + B3 | 9,5 % | 79,2 % |
| *Pour comparer : B3 seul* | *10,6 %* | *80,8 %* |

L'avantage de B1+B3 sur B3 n'est pas net en moyenne (−0,3 à +2,7 points). B1 est ici allégée : une seule variante d'éclairage
par image, faute de mémoire.

**Ablations demandées par le sujet**

| Ablation | Sur images synthétiques | Sur vraies images |
|---|---|---|
| Couches | Fait | v1 seulement, sur `bottle` |
| Taille de la banque | Fait | v1 seulement, sur `bottle` |
| Nombre d'images cibles (QR4) | Fait | v1 seulement, sur `bottle` |
| Une famille de B1 à la fois | Fait | v1 seulement, sur `bottle` |
| B2a, B2b, B2c | Fait | Exploratoire, 4 objets VisA |
| B4 | Non réalisée (facultative) | Non réalisée |

Les essais synthétiques vérifient le logiciel. Ils ne disent rien de la performance réelle.

**Ce qui manque.** Les ablations sur vraies images, et la comparaison avec un modèle d'une autre famille et une méthode
d'adaptation récente (versions simplifiées dans la v1 seulement).

**Fichiers.** `src/lightshift/methods/invariant_bank.py`, `src/lightshift/study/`,
[traçabilité](../TRACEABILITY_MATRIX.md), [comparateurs](../COMPARATORS.md).
