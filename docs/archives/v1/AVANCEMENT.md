# Bilan de livraison · LightShift-PatchCore

> **Document archivé (livraison v1, décembre 2026).** Tous les résultats ci-dessous viennent de vraies images MVTec AD, avec le protocole v1 (α = 5 %, F1, 3 catégories). Ils sont exploratoires et **hors protocole gelé v2.2**. Les ablations et comparaisons citées sont partielles. État actuel du projet : [README](../../../README.md) et [matrice de traçabilité](../../TRACEABILITY_MATRIX.md).

## Livraison expérimentale

**Équipe — Abdelbari BENOUARRAK, Yassine FARAH et Saad BENHAIMER.**

Le système estime un score d’anomalie par image et une carte de distances par pixel. Les études ont été menées sur le test officiel MVTec AD de trois catégories, avec des variations synthétiques. L’application de démonstration traite des images de bouteilles.

[Rapport scientifique, 8 pages](../../Rapport_LightShift_PatchCore.pdf) · [Installation, démonstration et reproduction](../../REPRODUIRE.md) · [Synthèse des expériences](../../../results/multicategory/multicategory_summary.csv)

| Livrable | Résultat vérifié |
|---|---|
| Expériences principales | 261 originales de test, 3 catégories, 3 graines (17, 42, 73), 4 éclairages et 4 méthodes : 144 évaluations image |
| Localisation | AUROC pixel et AU-PRO jusqu’à FPR 0,30 sur les 3 catégories, 4 éclairages, graine 42 ; cartes source et alignée |
| Robustesse | Bootstrap apparié, test exact de McNemar et correction de Holm ; transfert de seuil entre éclairages |
| Ablations complémentaires | Banc compact bottle, 5 familles photométriques à 3 sévérités, flou, perspective, budgets de banque, couches, tailles cibles, B2 par canal, par instance et CORAL |
| Comparaisons | Banque augmentée B1 à budget égal (diagnostic seulement : banque contenant la famille testée, voir ci-dessous), modèle gaussien local de type PaDiM et adaptation locale par transport optimal d’après Liao et al. |
| Démonstration | Application web locale, deux cartes, historique des scores, profils de luminosité, API FastAPI et calibration réelle testée |
| Reproductibilité | Modèle de démonstration, journal MLflow, tests locaux, configuration CI et recette Docker |

### Conclusions à 60 % de luminosité

Le tableau donne la moyenne du F1 **sur trois graines**, ainsi que l’AU-PRO à la **graine 42**. Chaque catégorie conserve son jeu de test officiel. Les neuf expériences catégorie–graine recouvrent 261 originales distinctes.

| Catégorie | F1 référence moyen | F1 B2+B3 moyen | AU-PRO référence | AU-PRO B2 |
|---|---:|---:|---:|---:|
| bottle | 0,863 | 0,956 | 0,837 | 0,913 |
| grid | 0,853 | 0,273 | 0,795 | 0,664 |
| transistor | 0,890 | 0,927 | 0,927 | 0,932 |

**B1 : affirmation de robustesse retirée (29 décembre 2026).** La banque B1 « mixte » du banc compact contient les cinq familles de décalage au niveau 2, y compris la luminosité à 60 % sur laquelle elle est testée ([`compact_study.py`](../../../experiments/compact_study.py), lignes 65 à 72). Le F1 de 0,967 contre 0,863 pour la référence mesure donc la mémoire de la banque, pas sa robustesse à un éclairage nouveau. Ces chiffres restent dans `results/compact/metrics.csv` comme **résultat diagnostique uniquement**. B1 sera réévalué avec une famille de décalage absente de sa banque (« toutes sauf une », [docs/PROTOCOL.md](../../PROTOCOL.md)). Voir [docs/AUDIT.md](../../AUDIT.md), point W1.

**Sensibilité sur les grilles.** Avec un lot B3 fixe, cinq tirages B2 donnent de 0 à 36 défauts détectés sur 57 à 60 %. À B2 fixe, 99,85 % des lots B3 donnent un F1 inférieur à la référence dans l’étude exhaustive sur la réserve de 50 normales.

**Périmètre de validation.** La voie de repli sur MVTec AD synthétique a été retenue. Aucun résultat officiel MVTec AD 2 ni contrôle indépendant par une équipe tierce n’a été obtenu. Le serveur FastAPI a été testé localement. La construction Docker reste à vérifier avec un moteur disponible et le workflow GitHub Actions s’exécute à chaque push. B4 était optionnel. L’étude de drift et le banc compact sont des analyses exploratoires ; les hypothèses n’ont pas fait l’objet d’un préenregistrement prospectif.

## Historique du pilote · graine 42

## Question étudiée

Quand l’éclairage baisse, PatchCore continue-t-il à classer les bouteilles défectueuses devant les bouteilles saines ? Son seuil d’alarme reste-t-il utilisable ? Nous mesurons le classement par l’AUROC et les décisions par le F1, les fausses alertes et les défauts manqués.

## Travail réalisé

Le pilote comprend une banque de 697 patchs sains, un seuil de référence et quatre niveaux de luminosité. Les mêmes 83 images de test (20 saines et 63 défectueuses) sont évaluées dans chaque condition. Les originales de test sont séparées des images de calibration.

**Expérience du pilote.** B2 aligne les descripteurs des patchs à partir de 20 bouteilles saines sous le nouvel éclairage. B3 fixe ensuite le seuil sur les scores alignés de 20 autres bouteilles saines. Nous avons calculé ces 80 scores de calibration (20 par éclairage) et appliqué les quatre seuils obtenus aux scores B2 du test. La banque et les scores de test proviennent du pilote précédent, avec la même graine 42.

| Luminosité | AUROC référence / B2 | F1 référence | F1 B2 | F1 B3 | F1 B2+B3 | Fausses alertes B2+B3 sur 20 | Défauts manqués B2+B3 sur 63 |
|---|---|---:|---:|---:|---:|---:|---:|
| 100 % | 1,000 / 1,000 | 1,000 | 1,000 | 0,992 | 0,992 | 1 | 0 |
| 80 % | 0,983 / 0,998 | 0,863 | 0,992 | 0,976 | 0,992 | 1 | 0 |
| 60 % | 0,966 / 0,986 | 0,863 | 0,863 | 0,960 | 0,968 | 1 | 3 |
| 40 % | 0,949 / 0,968 | 0,863 | 0,863 | 0,950 | 0,952 | 2 | 4 |

## Interprétation

Dès 80 % de luminosité, le seuil source déclenche une alerte sur **les 83 images**. Le F1 de 0,863 peut sembler élevé parce que 63 des 83 bouteilles présentent un défaut. Pourtant, la référence rejette toutes les bouteilles saines. Son AUROC de 0,983 montre que les scores conservent encore une bonne capacité de classement.

À 60 %, B2 améliore le classement mais laisse les 20 fausses alertes au seuil source. Avec le seuil recalibré, B2+B3 conserve 60 détections sur 63 et accepte 19 bouteilles saines sur 20. À 40 %, le choix dépend du coût des erreurs. B3 seul donne zéro fausse alerte et manque six défauts. B2+B3 retrouve deux de ces détections en nombre total, au prix de deux fausses alertes. Sous éclairage d’origine, la référence obtient le meilleur F1 avec B2 seul.

## Validation sur trois catégories

Les quatre méthodes ont été évaluées à 100 %, 80 %, 60 % et 40 % de luminosité sur 261 images de test distinctes, avec la graine 42. Le tableau présente la condition à **60 % de luminosité**.

| Catégorie | Images saines / défectueuses | Fausses alertes, référence → B2+B3 | Défauts manqués, référence → B2+B3 | F1, référence → B2+B3 |
|---|---:|---:|---:|---:|
| bottle | 20 / 63 | 20 → 1 | 0 → 3 | 0,863 → 0,968 |
| grid | 21 / 57 | 4 → 0 | 15 → 51 | 0,816 → 0,190 |
| transistor | 60 / 40 | 2 → 5 | 1 → 0 | 0,963 → 0,941 |

Chaque catégorie dispose de sa propre banque de 697 patchs, construite à partir de 89 images saines. Nous utilisons 20 normales pour le seuil source, 20 autres pour estimer les statistiques B2 et 20 autres pour calibrer B3. Les images de test appartiennent aux lots officiels de MVTec AD. Pour les deux nouvelles catégories, le script sélectionne le même budget de données que pour les bouteilles et utilise les distances euclidiennes de PyTorch en précision simple. Les scores des bouteilles proviennent du notebook initial.

Le tableau complet donne les différences de F1 et leurs intervalles à 95 %, estimés par 4 000 rééchantillonnages appariés des mêmes images, séparément pour les saines et les défectueuses. Ces intervalles décrivent l’incertitude sur le jeu de test à seuils fixés pour cette graine. [Résultats par éclairage](../../../results/multicategory/multicategory_summary.csv) · [Défauts détectés et manqués par type](../../../results/multicategory/recall_by_defect.csv).

**Analyse d’échec sur les grilles.** À 60 % de luminosité, B2+B3 détecte 6 défauts sur 57. Il manque les 12 grilles déformées (`bent`) et les 11 défauts de colle (`glue`). Avec les mêmes scores alignés, B2 seul détecte 54 défauts sur 57, au prix de 13 fausses alertes. Le seuil B3 est le maximum des 20 scores sains alignés (3,439 ici, contre 2,977 pour le deuxième score le plus élevé). Cette observation a motivé l’expérience contrôlée de l’étape 10.

## Étape 10 — Sensibilité du seuil B3 sur les grilles

Nous avons conservé la banque de 697 patchs, les statistiques B2 de la graine 42 et les scores des 78 grilles de test (21 saines et 57 défectueuses). Seul le choix des 20 normales B3 varie, au sein des 50 images réservées à cet usage. Les scores recalculés pour les 20 normales du pilote à chaque éclairage reproduisent les valeurs archivées à la tolérance numérique près.

À 5 % de fausses alertes visées, le seuil conforme pour 20 normales est leur score maximal. Pour une réserve triée de 50 images, le maximum d’un lot de 20 occupe le rang k dans exactement C(k−1,19) lots. Cette propriété permet de pondérer 31 rangs et de couvrir exactement les 47 129 212 243 960 lots équiprobables de 20 images, sans simuler de nouvelles images ni choisir le meilleur seuil sur le test.

| Luminosité | Méthode | F1 du tirage initial | F1 moyen sur les lots | Lots avec F1 inférieur à la référence | Défauts détectés selon le lot (sur 57) |
|---|---|---:|---:|---:|---:|
| 100 % | B3 | 0,857 | 0,837 | 40,0 % | 38 à 56 |
| 100 % | B2+B3 | 0,100 | 0,319 | 100,0 % | 3 à 54 |
| 80 % | B3 | 0,881 | 0,826 | 40,0 % | 34 à 56 |
| 80 % | B2+B3 | 0,100 | 0,313 | 99,9 % | 3 à 55 |
| 60 % | B3 | 0,763 | 0,769 | 79,3 % | 34 à 56 |
| 60 % | B2+B3 | 0,190 | 0,366 | 99,9 % | 6 à 55 |
| 40 % | B3 | 0,681 | 0,663 | 100,0 % | 25 à 55 |
| 40 % | B2+B3 | 0,324 | 0,462 | 100,0 % | 11 à 55 |

À 60 % de luminosité, le lot initial donnait six défauts détectés. Avec la même banque et les mêmes scores de test, 40,0 % des lots en détectent six ou moins. Ces proportions décrivent la réserve disponible et ce jeu de test. Les effets d’une autre banque, d’un autre lot B2 ou d’un éclairage réel demandent des expériences distinctes.

[Tableau de synthèse](../../../results/grid_sensitivity/b3/summary.csv) · [Distribution exacte des seuils et des erreurs](../../../results/grid_sensitivity/b3/threshold_distribution.csv) · [Scores individuels des normales](../../../results/grid_sensitivity/b3/pool_scores.csv)
