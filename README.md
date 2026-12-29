# LightShift-PatchCore

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Wide_ResNet_50_2-EE4C2C?logo=pytorch&logoColor=white)
![MVTec AD](https://img.shields.io/badge/MVTec_AD-bottle%20%7C%20grid%20%7C%20transistor-365D61)

## Livraison expérimentale

**Équipe — Abdelbari BENOUARRAK, Yassine FARAH et Saad BENHAIMER.**

Le système estime un score d’anomalie par image et une carte de distances par pixel. Les études ont été menées sur le test officiel MVTec AD de trois catégories, avec des variations synthétiques. L’application de démonstration traite des images de bouteilles.

[Rapport scientifique, 8 pages](docs/Rapport_LightShift_PatchCore.pdf) · [Installation, démonstration et reproduction](docs/REPRODUIRE.md) · [Synthèse des expériences](results/multicategory/multicategory_summary.csv)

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

**B1 : affirmation de robustesse retirée (29 décembre 2026).** La banque B1 « mixte » du banc compact contient les cinq familles de décalage au niveau 2, y compris la luminosité à 60 % sur laquelle elle est testée ([`compact_study.py`](experiments/compact_study.py), lignes 65 à 72). Le F1 de 0,967 contre 0,863 pour la référence mesure donc la mémoire de la banque, pas sa robustesse à un éclairage nouveau. Ces chiffres restent dans `results/compact/metrics.csv` comme **résultat diagnostique uniquement**. B1 sera réévalué avec une famille de décalage absente de sa banque (« toutes sauf une », [docs/PROTOCOL.md](docs/PROTOCOL.md)). Voir [docs/AUDIT.md](docs/AUDIT.md), point W1.

**Sensibilité sur les grilles.** Avec un lot B3 fixe, cinq tirages B2 donnent de 0 à 36 défauts détectés sur 57 à 60 %. À B2 fixe, 99,85 % des lots B3 donnent un F1 inférieur à la référence dans l’étude exhaustive sur la réserve de 50 normales.

**Périmètre de validation.** La voie de repli sur MVTec AD synthétique a été retenue. Aucun résultat officiel MVTec AD 2 ni contrôle indépendant par une équipe tierce n’a été obtenu. Le serveur FastAPI a été testé localement. La construction Docker reste à vérifier avec un moteur disponible et le workflow GitHub Actions s’exécute à chaque push. B4 était optionnel. L’étude de drift et le banc compact sont des analyses exploratoires ; les hypothèses n’ont pas fait l’objet d’un préenregistrement prospectif.

## Lancer la démo locale

Une fois les dépendances installées, lancer `scripts\Lancer_Demo.cmd` et ouvrir http://127.0.0.1:8765. [Guide de reproduction](docs/REPRODUIRE.md).

## Organisation du dépôt et signification des chemins

Tous les chemins du projet sont centralisés dans [`src/lightshift/paths.py`](src/lightshift/paths.py), ce qui permet d’exécuter les scripts, tests et conteneurs indépendamment du répertoire courant.

| Dossier / Fichier | Signification et contenu |
|---|---|
| [`src/lightshift/`](src/lightshift/) | **Package Python principal**. Protocole v2 (jalon 1) : `conformal.py` (seuil conforme, p-valeurs, refus des échantillons trop petits, limite de tolérance, 200 tirages), `splits.py` (groupes disjoints par scène, allocations correction/calibration), `shifts.py` (décalages contrôlés, règle « toutes sauf une » pour B1), `metrics.py` (FPR, rappel, AUROC par éclairage, AU-PRO à 0,30 et 0,05, bootstrap sur les catégories, Holm), `runlog.py` (commit, configuration, graine, identifiants d’images) et `config.py` (protocole actif v2.2 : [`configs/protocol_v2.2.toml`](configs/protocol_v2.2.toml) ; v2.1 conservé dans [`configs/protocol.toml`](configs/protocol.toml) ; voir [docs/PROTOCOL.md](docs/PROTOCOL.md)), `m2ad.py` (protocole M2AD mono-vue inter-éclairage, non officiel). Préparation du jalon 2 : `patchcore.py` (PatchCore conforme au code des auteurs, vérifié étape par étape) et `reproduction.py` (critère de reproduction, [`configs/reproduction.toml`](configs/reproduction.toml)) ; voir [docs/MILESTONE2_PREP.md](docs/MILESTONE2_PREP.md). La reproduction elle-même est **non exécutée**. Version 1 : `paths.py` (constantes de chemins), `imaging.py` (Wide ResNet-50-2 gelé et décalages photométriques), `calibration.py` (seuil conforme B3, coreset k-Center, alignements B2/instance/CORAL), `metrics.py` (AUROC pixel et AU-PRO@0.30) et `detector.py` (détecteur PatchCore `bottle`). |
| [`app/`](app/) | **Service d’inspection industrielle** : `service.py` (API REST FastAPI `/predict`, `/calibrate`, `/health`, `/metrics`, `/example`) et `static/inspection.html` (interface web côte à côte). |
| [`experiments/`](experiments/) | **Protocoles expérimentaux reproductibles** : pilote (`evaluate_pilot.py`, `step08_calibration.py`), multi-catégories (`validate_categories.py`, `summarize_categories.py`), localisation (`pixel_benchmark.py`), sensibilité `grid` (`grid_calibration_study.py`, `grid_b2_study.py`), banc compact (`build_features.py`, `compact_study.py`, `robust_adaptation.py`, `drift_localization.py`), tests statistiques (`paired_tests.py`, `lighting_drift.py`), suivi MLflow (`track_results.py`) et génération PDF (`make_report.py`). |
| [`notebooks/`](notebooks/) | **Exploration interactive** : [`LightShift_01.ipynb`](notebooks/LightShift_01.ipynb) retraçant les étapes 1 à 8 du pilote sur `bottle` (graine 42). |
| [`tests/`](tests/) | **Tests automatisés** : `test_calibration.py` (couverture conforme, petits échantillons, égalités) et `test_delivery.py` (métriques pixel jouets, alignement identité, contrat FastAPI). |
| [`artifacts/`](artifacts/) | **Artefacts de référence versionnés** : `splits/bottle_splits_seed42.csv` (répartition sans fuite des 209 normales) et `models/` (`bottle_bank.npy`, `bottle_stats.npz`). |
| [`results/`](results/) | **Tableaux expérimentaux vérifiables** classés par étude : `pilot/`, `multicategory/`, `pixel/`, `grid_sensitivity/`, `compact/` et `stats/`. |
| [`docs/`](docs/) | **Documentation et rapport** : [`Rapport_LightShift_PatchCore.pdf`](docs/Rapport_LightShift_PatchCore.pdf), [`REPRODUIRE.md`](docs/REPRODUIRE.md), [`AVANCEMENT.md`](docs/AVANCEMENT.md) et [`Guide_LightShift_Etapes_01_a_09.md`](docs/Guide_LightShift_Etapes_01_a_09.md). |
| [`scripts/`](scripts/) | **Utilitaires** : [`Lancer_Demo.cmd`](scripts/Lancer_Demo.cmd) pour démarrer le serveur local sous Windows. |
| `outputs/` | *(Ignoré par Git)* Cache local de descripteurs (`outputs/compact/*.npz`) et exécutions MLflow locales (`outputs/mlruns/`). |

## Résultats du pilote sur les bouteilles

Les quatre méthodes sont évaluées sur les mêmes 83 bouteilles à chaque luminosité. Le score F1 traite un défaut comme la classe positive. Les deux dernières colonnes donnent les erreurs de la méthode combinée.

| Luminosité | F1 référence | F1 B2 | F1 B3 | F1 B2+B3 | Fausses alertes B2+B3 sur 20 | Défauts manqués B2+B3 sur 63 |
|---|---:|---:|---:|---:|---:|---:|
| 100 % | 1,000 | 1,000 | 0,992 | 0,992 | 1 | 0 |
| 80 % | 0,863 | 0,992 | 0,976 | 0,992 | 1 | 0 |
| 60 % | 0,863 | 0,863 | 0,960 | 0,968 | 1 | 3 |
| 40 % | 0,863 | 0,863 | 0,950 | 0,952 | 2 | 4 |

À 60 %, l’alignement B2 fait passer l’AUROC de 0,966 à 0,986. Le classement s’améliore, mais les 20 bouteilles saines dépassent toujours le seuil source. C’est la recalibration de ce seuil sur les scores alignés qui ramène les fausses alertes à une. À 40 %, le choix dépend du coût des erreurs en inspection industrielle. B3 seul manque six défauts et accepte toutes les bouteilles saines. B2+B3 manque quatre défauts et rejette deux bouteilles saines.

## Validation sur trois catégories

Les quatre méthodes ont été évaluées à 100 %, 80 %, 60 % et 40 % de luminosité sur 261 images de test distinctes, avec la graine 42. Le tableau présente la condition à **60 % de luminosité**.

| Catégorie | Images saines / défectueuses | Fausses alertes, référence → B2+B3 | Défauts manqués, référence → B2+B3 | F1, référence → B2+B3 |
|---|---:|---:|---:|---:|
| bottle | 20 / 63 | 20 → 1 | 0 → 3 | 0,863 → 0,968 |
| grid | 21 / 57 | 4 → 0 | 15 → 51 | 0,816 → 0,190 |
| transistor | 60 / 40 | 2 → 5 | 1 → 0 | 0,963 → 0,941 |

Chaque catégorie dispose de sa propre banque de 697 patchs, construite à partir de 89 images saines. Nous utilisons 20 normales pour le seuil source, 20 autres pour estimer les statistiques B2 et 20 autres pour calibrer B3. Les images de test appartiennent aux lots officiels de MVTec AD. Pour les deux nouvelles catégories, le script sélectionne le même budget de données que pour les bouteilles et utilise les distances euclidiennes de PyTorch en précision simple. Les scores des bouteilles proviennent du notebook initial.

Le tableau complet donne les différences de F1 et leurs intervalles à 95 %, estimés par 4 000 rééchantillonnages appariés des mêmes images, séparément pour les saines et les défectueuses. Ces intervalles décrivent l’incertitude sur le jeu de test à seuils fixés pour cette graine. [Résultats par éclairage](results/multicategory/multicategory_summary.csv) · [Défauts détectés et manqués par type](results/multicategory/recall_by_defect.csv).

**Analyse d’échec sur les grilles.** À 60 % de luminosité, B2+B3 détecte 6 défauts sur 57. Il manque les 12 grilles déformées (`bent`) et les 11 défauts de colle (`glue`). Avec les mêmes scores alignés, B2 seul détecte 54 défauts sur 57, au prix de 13 fausses alertes. Le seuil B3 est le maximum des 20 scores sains alignés (3,439 ici, contre 2,977 pour le deuxième score le plus élevé). Cette observation a motivé l’expérience contrôlée de l’étape 10.

## Architecture algorithmique

Une version simplifiée de PatchCore extrait les caractéristiques des couches `layer2` et `layer3` d’un Wide ResNet-50-2 gelé. Chaque image fournit 784 vecteurs de patchs. La banque mémoire conserve 697 représentants parmi les 69 776 patchs sains candidats. Pour chaque image inspectée, le patch le plus éloigné de son voisin sain le plus proche détermine le score d’anomalie.

```mermaid
flowchart TD
    A["89 bouteilles saines sources"] --> M["Banque de 697 patchs"]
    T["Image à inspecter"] --> F["Descripteurs de patchs"]
    F --> D["Distance à la banque"]
    F --> B["B2 · Alignement par canal"]
    N["20 normales cibles pour B2"] --> B
    B --> D
    M --> D
    D --> S["Score image"]
    S --> P["Décision au seuil source"]
    S --> Q["Décision au seuil B3"]
    C["20 autres normales cibles pour B3"] --> Q
```

| Méthode | Descripteurs utilisés | Origine du seuil d’alarme |
|---|---|---|
| Référence | Descripteurs du réseau gelé | Scores de 20 normales sous l’éclairage source |
| B2 | Moyenne et écart-type par canal alignés sur la source | Même seuil que la référence |
| B3 | Mêmes descripteurs que la référence | Scores de 20 normales sous l’éclairage cible |
| B2+B3 | Descripteurs alignés par B2 | Scores des 20 normales de B3 après le même alignement |

## Protocole expérimental

Les 209 images normales d’entraînement de MVTec AD `bottle` sont réparties **avant** de modifier leur luminosité. La graine 42 fixe le découpage. Les images de test sont réservées à l’évaluation.

| Groupe | Images disponibles | Utilisation |
|---|---:|---|
| Banque source | 89 | Décrire les régions saines |
| Calibration source | 20 | Fixer le seuil initial |
| Réserve cible B2 | 50 | Sélectionner 20 normales pour estimer les statistiques par canal |
| Réserve cible B3 | 50 | Sélectionner 20 autres normales pour recalibrer le seuil |

B2+B3 utilise donc **40 normales cibles distinctes** par éclairage. Avec 20 scores de calibration et un taux de fausses alertes visé de 5 %, le seuil conforme correspond au plus grand des 20 scores. Une image déclenche une alerte si son score dépasse ce seuil. Sur les 20 bouteilles saines du test, une seule erreur représente déjà cinq points de pourcentage. [Consulter le découpage des images](artifacts/splits/bottle_splits_seed42.csv).

## Reproduire les résultats

**Recalculer les métriques à partir des scores fournis** prend uniquement les CSV du dépôt en entrée. Depuis la racine du projet, dans PowerShell, avec Python 3.12 installé, exécuter les commandes suivantes.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-service.txt
.\.venv\Scripts\python -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python -m unittest discover -s tests -t . -v
.\.venv\Scripts\python experiments/evaluate_pilot.py
```

Le script écrit 16 lignes, une par méthode et par luminosité, avec l’AUROC, la précision moyenne (AP), le F1, le rappel, le taux de fausses alertes et la matrice de confusion. [Ouvrir le tableau produit](results/pilot/comparison.csv).

**Rejouer l’expérience depuis les images.** Ouvrir le notebook depuis la racine dans VS Code, sélectionner le noyau Python de `.venv`, puis exécuter les cellules dans l’ordre. Le premier lancement récupère les poids ImageNet et les données via KaggleHub. Pour utiliser une copie locale de MVTec AD, définir `MVTEC_AD_ROOT` sur le dossier parent de `bottle` avant de lancer le noyau. [Ouvrir le notebook](notebooks/LightShift_01.ipynb).

## Rejouer la validation sur plusieurs catégories

Pour reproduire les expériences multi-catégories, remplacer le chemin par le dossier MVTec AD qui contient les sous-dossiers `grid` et `transistor`, puis lancer les commandes depuis la racine du projet.

~~~powershell
.\.venv\Scripts\python experiments/validate_categories.py --root "C:\donnees\mvtec-ad" --categories grid transistor --seeds 42
.\.venv\Scripts\python experiments/summarize_categories.py
~~~

La seconde commande vérifie les décisions à partir des scores fournis et reconstruit les synthèses sans charger les images. Les sorties par catégorie contiennent le manifeste, les scores individuels et les 16 combinaisons méthode–luminosité.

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

À 60 % de luminosité, le lot initial donnait six défauts détectés. Avec la même banque et les mêmes scores de test, 40,0 % des lots en détectent six ou moins. Ces proportions décrivent la réserve disponible et ce jeu de test. Les résultats des tirages B2 supplémentaires figurent en tête de ce document.

[Tableau de synthèse](results/grid_sensitivity/b3/summary.csv) · [Distribution exacte des seuils et des erreurs](results/grid_sensitivity/b3/threshold_distribution.csv) · [Scores individuels des normales](results/grid_sensitivity/b3/pool_scores.csv)

Depuis la racine du projet, la commande suivante reconstruit les résultats depuis les CSV. Ajouter l’option `--root` suivie du dossier parent de MVTec AD pour recalculer aussi les scores des normales.

~~~powershell
.\.venv\Scripts\python experiments/grid_calibration_study.py
~~~
