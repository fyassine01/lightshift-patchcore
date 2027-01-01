# Reproduire LightShift-PatchCore

## Ouvrir la démonstration

Depuis la racine du projet, sous Windows et avec Python 3.12 :

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-service.txt
.\.venv\Scripts\python -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python -m uvicorn app.service:app --host 127.0.0.1 --port 8765
~~~

Ouvrir **http://127.0.0.1:8765**. Une fois l’environnement installé, un double-clic sur `scripts\Lancer_Demo.cmd` démarre également le service. Le bouton **Voir un exemple mesuré** affiche une vraie cassure de bouteille à 60 % à partir de scores archivés, sans photo à fournir ni poids à télécharger. L’application sert la catégorie **bottle**. Charger une image locale de `bottle/test`, sélectionner une luminosité, puis cliquer sur **Inspecter**. Relancer l’inspection de la même photo à une autre luminosité pour voir évoluer les scores. Une seule échelle de couleur est utilisée pour les deux cartes d’une même comparaison. Elle est remise à l’échelle à chaque inspection.

L’archive inclut la banque de 697 patchs et les moments par canal du pilote dans `artifacts/models/`. Au premier démarrage, torchvision lit les poids Wide ResNet-50-2 ImageNet V1 dans le cache Torch, ou les télécharge s’ils sont absents. Les images MVTec restent locales. Aucune image envoyée à la démo locale n’est conservée après la requête.

| Route | Entrée | Résultat |
|---|---|---|
| GET /health | Aucune | Chargement du détecteur et état |
| GET /metrics | Aucune | Prédictions, calibrations et profils actifs du processus |
| POST /predict | JSON avec `image` encodée en base64, `factor` parmi 1, 0.8, 0.6 et 0.4 | Deux scores, seuils, alarmes, cartes PNG en base64 et latence |
| POST /calibrate | Listes JSON `alignment` et `calibration`, chacune avec 20 images base64 saines et disjointes | Identifiant du profil, seuil B2+B3, temps de calibration |

Pour un nouvel éclairage réel, prendre deux lots différents de normales de bouteille sous cet éclairage. Après calibration, fournir l’identifiant dans `profile` à `/predict`, avec `factor=1`. Les profils sont en mémoire dans un seul processus. La documentation interactive est disponible dans `/docs`.

## Vérifier les résultats fournis

Depuis la racine du projet, les commandes suivantes utilisent uniquement les CSV déjà calculés dans `results/` :

~~~powershell
.\.venv\Scripts\python -m unittest discover -s tests -t . -v
.\.venv\Scripts\python experiments/evaluate_pilot.py
.\.venv\Scripts\python experiments/summarize_categories.py
.\.venv\Scripts\python experiments/paired_tests.py
.\.venv\Scripts\python experiments/lighting_drift.py
.\.venv\Scripts\python experiments/grid_calibration_study.py
.\.venv\Scripts\python experiments/make_report.py
~~~

Le test d’intégration des vraies images se déclenche lorsque `MVTEC_AD_ROOT` est défini. Les autres tests couvrent notamment le seuil conforme, les égalités, les cartes parfaites, la pondération des régions, l’alignement identité et les entrées invalides.

## Recalculer depuis les images

Placer `MVTEC_AD_ROOT` sur le dossier qui contient `bottle`, `grid` et `transistor`. L’exemple ci-dessous correspond au cache KaggleHub utilisé lors de l’étude.

~~~powershell
$env:MVTEC_AD_ROOT = "$HOME/.cache/kagglehub/datasets/ipythonx/mvtec-ad/versions/2"
~~~

1. Ouvrir `notebooks/LightShift_01.ipynb` dans le noyau `.venv` de ce projet. Exécuter dans l’ordre pour reconstruire les huit premières étapes sur bottle, graine 42. La banque et les statistiques intermédiaires sont écrites dans `outputs/`. Pour actualiser la démonstration avec les résultats du notebook, recopier ensemble `outputs/bottle_step03_seed42/bank.npy` vers `artifacts/models/bottle_bank.npy`, `outputs/bottle_step07_b2_n20_seed42/stats.npz` vers `artifacts/models/bottle_stats.npz` et conserver `results/pilot/comparison.csv` du même run.
2. Reconstituer les expériences par catégorie, les analyses contrôlées et la localisation. Les deux graines supplémentaires modifient à la fois le découpage et le coreset. Les études sur grid font varier seulement l’un des deux lots cibles.

~~~powershell
.\.venv\Scripts\python experiments/validate_categories.py --root $env:MVTEC_AD_ROOT --categories grid transistor --seeds 42
.\.venv\Scripts\python experiments/validate_categories.py --root $env:MVTEC_AD_ROOT --categories bottle grid transistor --seeds 17 73
.\.venv\Scripts\python experiments/summarize_categories.py
.\.venv\Scripts\python experiments/paired_tests.py
.\.venv\Scripts\python experiments/lighting_drift.py
.\.venv\Scripts\python experiments/grid_calibration_study.py --root $env:MVTEC_AD_ROOT
.\.venv\Scripts\python experiments/grid_b2_study.py --root $env:MVTEC_AD_ROOT
.\.venv\Scripts\python experiments/pixel_benchmark.py --root $env:MVTEC_AD_ROOT --categories bottle grid transistor
~~~

3. Rejouer le banc compact sur bottle. Cinq familles photométriques sont évaluées à trois sévérités. Le cache intermédiaire (`outputs/compact/`) permet de reprendre une extraction interrompue. Utiliser un nouveau dossier de cache si les images, les poids ou la configuration changent. `experiments/compact_study.py` accepte `--cache` comme les autres scripts de ce banc.

~~~powershell
.\.venv\Scripts\python experiments/build_features.py --root $env:MVTEC_AD_ROOT
.\.venv\Scripts\python experiments/compact_study.py
.\.venv\Scripts\python experiments/robust_adaptation.py --root $env:MVTEC_AD_ROOT
.\.venv\Scripts\python experiments/drift_localization.py --root $env:MVTEC_AD_ROOT
.\.venv\Scripts\python experiments/make_report.py
~~~

**Budgets et conventions.** Le pilote principal a 784 patchs de 1 536 dimensions par image. Le banc compact en a 64 de 96 dimensions, dont 48 par couche. Pour B1, une originale sur deux subit une transformation de niveau 2. La banque mixte alterne les cinq familles. L’évaluation à luminosité 0,6 contient les ablations coreset, couches, taille du lot et familles de B1. Un seuil infini est le résultat conforme attendu pour 1 ou 5 normales à α = 0,05. Pour n = 0, on conserve la référence source. Les rotations de 90 degrés et cinq mini-lots de quatre normales sont utilisés uniquement lors de l’adaptation de la comparaison de transport optimal. L’implémentation reproduit le principe publié avec un autre budget de calcul. Les comparaisons au seuil oracle utilisent les étiquettes uniquement à titre diagnostique.

## Suivi d’expériences

La commande `python experiments/track_results.py` s’exécute dans un environnement Python disposant de MLflow (version locale de validation 2.6.0). Elle importe les tableaux de résultats dans le stockage local de MLflow et les conserve comme artefacts. Les exécutions terminées sont identifiées par le SHA-256 du CSV pour permettre un nouvel import. Rejouer la commande depuis la racine du projet, puis lancer dans le même dossier :

~~~powershell
mlflow ui --backend-store-uri ./outputs/mlruns --host 127.0.0.1 --port 5000
~~~

## Docker et intégration continue

La recette sert l’API et l’interface sur le port 8000 du conteneur. Avec un moteur Docker disponible, lancer depuis la racine du dépôt :

~~~powershell
docker build -t lightshift-patchcore .
docker run --rm -p 127.0.0.1:8765:8000 -v torch-cache:/root/.cache/torch lightshift-patchcore
~~~

Libérer le port 8765 si la démonstration Python l’occupe. Le premier lancement dans un cache vide télécharge les poids. Dans l’ancienne version, le workflow GitHub Actions (`.github/workflows/verify.yml`) vérifie les tests unitaires, reconstruit les synthèses des scores et régénère le rapport PDF. Dans la version actuelle, `verify.yml` n’exécute plus que les tests et un contrôle de non-modification ; les scripts v1 passent dans le workflow manuel `legacy-reporting.yml`. `verify.yml` et `synthetic-demo.yml` ont réussi sur GitHub le 1er janvier 2027 ; `legacy-reporting.yml` n’y a jamais été lancé, et l’image Docker n’a jamais été construite. Les images privées du jeu de données ne sont pas nécessaires aux tests de CI. Les images MVTec AD sont disponibles auprès de MVTec sous licence CC BY-NC-SA 4.0.

## Parcours de démonstration pour la soutenance

1. Ouvrir la page d’inspection et charger une bouteille saine de `test/good`. Comparer le score et le seuil à 100 %, puis à 60 %. Expliquer que l’AUROC mesure l’ordre des scores alors que l’alarme dépend du seuil.
2. Charger `test/broken_large/000.png` à 60 %. Comparer les cartes avec le masque officiel. L’exemple vérifié et les décisions chiffrées figurent dans `results/pilot/demo_check.json`.
3. Ouvrir les résultats de grid dans le rapport (`docs/Rapport_LightShift_PatchCore.pdf`). Montrer qu’avec la même banque et les mêmes images de test les deux lots de calibration peuvent modifier fortement les décisions.
4. Conclure par le périmètre. Les scores image couvrent trois catégories et les ablations compactes portent sur les bouteilles. L’interface locale sert le détecteur de bouteilles.

## Sources et droits

MVTec fournit les images et les annotations sous la licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Le masque de la figure de localisation est redimensionné depuis `bottle/ground_truth/broken_large/000_mask.png` de [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Le masque dérivé conserve cette licence. L’archive fournit les descripteurs et les scores produits par l’étude, ainsi qu’un exemple de masque et de carte. Les images RGB originales et les poids ImageNet sont acquis séparément.

## Jalons 3 et 4 : vérifications de développement (données synthétiques uniquement)

Les commandes ci-dessous n’ouvrent aucune image VisA, MVTec AD, MVTec AD 2 ou M2AD. Elles produisent des
images synthétiques en mémoire ; **aucun nombre qu’elles écrivent n’est un résultat scientifique**. Les sections
précédentes décrivent la livraison v1 archivée et restent inchangées. Le protocole gelé (`docs/PROTOCOL.md`,
v2.2) et le plan du jalon 3 (révision 7) ne sont pas modifiés.

~~~powershell
# Installation (API v2 et tests)
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-api.txt -r requirements-test.txt
.\.venv\Scripts\python -m pip install --no-build-isolation --no-deps -e .

# Suite complète, avec contrôle de non-modification de l’arbre de travail
.\.venv\Scripts\python scripts/check_worktree.py snapshot $env:TEMP\avant.json
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python scripts/check_worktree.py verify $env:TEMP\avant.json

# Chaîne complète sur données synthétiques, puis serveurs concurrents
.\.venv\Scripts\python scripts/demo_synthetic.py --out $env:TEMP\demo
.\.venv\Scripts\python scripts/smoke_multiworker.py --store $env:TEMP\mw_store --topology processes   # sous Windows
.\.venv\Scripts\python scripts/smoke_multiworker.py --store $env:TEMP\mw_store                         # Linux / CI : uvicorn --workers 2

# Éléments de preuve pour les décisions ouvertes (E1–E6, docs/DECISIONS_PENDING.md)
.\.venv\Scripts\python experiments/decision_evidence.py --out $env:TEMP\decision_evidence

# Étude QR3–QR6, lignes de base T1–T4, B3-tol, B2m et étude d’allocation P3 (synthétique)
.\.venv\Scripts\python experiments/next_study.py --plan
.\.venv\Scripts\python experiments/next_study.py --qr all --seeds 0 1 2 --draws 3 --out $env:TEMP\next_study

# Mêmes études avec l’AP (et le taux de défauts), le F1 et l’AU-PRO à 0,30 et 0,05 : définitions dans docs/METRICS.md
.\.venv\Scripts\python experiments/next_study.py --qr qr3 --seeds 0 1 2 --draws 3 --secondary-metrics --out $env:TEMP\qr3_secondary

# Ablation A1 (couches : layer2, layer3, les deux), synthétique, puis mémoire de la vraie classe (WRN50, poids aléatoires)
.\.venv\Scripts\python experiments/next_study.py --qr a1-layers --seeds 0 1 2 3 4 --out $env:TEMP\a1
.\.venv\Scripts\python experiments/layer_bank_memory.py --out $env:TEMP\layer_bank_memory.json

# Ablations A2 (taille du coreset) et A4 (une seule famille dans la banque B1), synthétique
.\.venv\Scripts\python experiments/next_study.py --qr a2-coreset --seeds 0 1 2 3 4 --out $env:TEMP\a2
.\.venv\Scripts\python experiments/next_study.py --qr a4-b1-family --seeds 0 1 2 3 4 --out $env:TEMP\a4
~~~

`--dataset` n’accepte que `synthetic` : toute autre valeur est refusée (code de sortie 2). L’étude `p3`
écrit `p8_selection_dry_run.json`, une **simulation** de la règle de sélection P8 : elle ne choisit rien pour
l’étude et n’écrit jamais `configs/visa_selection.json` (P21). Les paramètres T1 (`synthetic_t1_budget`),
T2 (`synthetic_t2_mode`) et B2m (`synthetic_b2m_weight`) viennent de `configs/study_next.toml`, section
`[baselines]`, statut `preliminary` : ce sont des valeurs de démonstration, pas des choix scientifiques.

Résultat attendu par graine : A1, 48 cellules exécutées ; A2, 96 cellules exécutées ; A4, 65 exécutées et 15 NOT RUN, car la banque contient la
famille testée (règle P13). Ces ablations n’utilisent aucune image cible : un seul tirage par graine, quel que soit `--draws`.

Le test de ressources du jalon 3 (`experiments/m3_synthetic_resource_test.py`, WRN50 à poids aléatoires,
environ 2 h par objet sur le processeur) et son rapport sont décrits dans
`docs/archives/jalons/MILESTONE3_STAGE4_REPORT.md`. Le pilote réel sur VisA (étape 6) n’est pas autorisé : il nécessite la
confirmation écrite de l’encadrant (D16) et l’enregistrement OSF (D19), ainsi que la mémoire et le disque
exigés par D12 et R6.
