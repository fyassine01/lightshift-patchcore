# Démonstration Streamlit : PatchCore, B2 et B3

**Démonstration exploratoire — PatchCore, B2 et B3, non équivalente à la validation scientifique officielle de LightShift.**

Étapes 1 à 4 : l'utilisateur importe ses images normales, calibre le seuil, puis teste d'autres images avec PatchCore + B3. Étape 5 : il choisit un changement d'éclairage et compare PatchCore à LightShift (B2 + B3). Les scores, seuils, décisions et heatmaps viennent du code du projet, sans simulation.

Un second onglet, « Résultats sur de vraies images », affiche les tableaux archivés de l'[étude VisA](RAPPORT_VISA_EXPLORATOIRE.md). Il ne calcule rien sur les images importées.

## Installation

Utiliser un environnement séparé, jamais `.venv` : Streamlit 1.69 remplace `starlette` et `uvicorn` par des versions que `fastapi==0.109.2` n'accepte pas.

```powershell
& "C:\Program Files\Python312\python.exe" -m venv D:\LightShift-demo\venv
D:\LightShift-demo\venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-streamlit.txt
```

Les poids WideResNet-50 doivent être dans le cache de torch. Leur SHA-256 est vérifié à chaque chargement.

## Lancement, depuis la racine du dépôt

Double-cliquer sur `scripts\Lancer_Streamlit.cmd`, ou :

```powershell
D:\LightShift-demo\venv\Scripts\python.exe -m streamlit run app/streamlit_demo/main.py --server.address localhost
```

Images synthétiques d'essai :

```powershell
D:\LightShift-demo\venv\Scripts\python.exe app/streamlit_demo/make_synthetic.py D:\LightShift-demo\images_synthetiques
D:\LightShift-demo\venv\Scripts\python.exe app/streamlit_demo/make_synthetic.py D:\LightShift-demo\images_grille grille
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `app/streamlit_demo/main.py` | Interface |
| `app/streamlit_demo/core.py` | Logique des étapes 1 à 4, sans Streamlit |
| `app/streamlit_demo/lighting.py` | Logique de l'étape 5, sans Streamlit |
| `app/streamlit_demo/results.py` | Onglet des résultats archivés |
| `app/streamlit_demo/make_synthetic.py` | Images synthétiques |
| `.streamlit/config.toml` | Accès local seulement, pas de statistiques d'usage |
| `tests/test_streamlit_demo.py` | Tests sur images synthétiques |

## Chaîne de calcul

| Étape | Code du projet |
|---|---|
| Modèle | `fix_seeds(0)` puis `PatchCore(PatchCoreConfig())` : même ordre que `experiments/reproduce_patchcore.py` |
| Preprocessing | `image_transform(config)` |
| Mémoire | `PatchCore.fit()`, par lots de 2 images |
| Scores et heatmap | `PatchCore.predict()` |
| Seuil | `threshold.calibrate()`, avec l'alpha lu dans le protocole gelé v2.2 |
| Décision | `conformal.is_defect()` : anomalie si score > seuil |

Le modèle est rechargé juste avant chaque construction, pour qu'une même sélection, dans le même ordre, donne la même mémoire.

## Étape 5 : changement d'éclairage

| Élément | Code du projet |
|---|---|
| Éclairage simulé, 5 familles, sévérités 1 à 3 | `shifts.apply_shift` par `pilot.transforms.pilot_tensor` : recadrage, décalage, normalisation |
| B2 | `alignment` variante `b2a`, avec un facteur limité à 2 par défaut (voir « Correctif »), sur l'embedding de 1 024 canaux ; statistiques source calculées sur tous les patches avant le coreset |
| B3 | `threshold.calibrate()` sur les images cibles que B2 n'a pas vues |
| Indice de dérive | `metrics.channel_drift`, mesuré sur les images de B3 |
| Alerte de dérive | `threshold.drift_alarm` (Mann-Whitney, 20 images au minimum) ; elle demande une vérification humaine et ne recalibre rien |

| Méthode | Score | Seuil |
|---|---|---|
| PatchCore | brut | étape 3, éclairage de référence |
| B3 seul (témoin) | brut | n images cibles |
| LightShift (B2 + B3) | après B2 | n − k images cibles, k pour B2 |

Il faut au moins 10 images cibles (1 pour B2, 9 pour B3) ; 30 sont conseillées (10 et 20 par défaut). La variante de B2 et la répartition k / n − k sont des **réglages de démonstration** : la sélection sur VisA prévue par le protocole n'est pas faite (`docs/DECISIONS_PENDING.md`).

## Correctif : échec de LightShift sur les grilles

**Constat (archives v1, vraies images MVTec, hors protocole gelé).** À 60 % de luminosité, B2+B3 détecte 1, 6 et 24 défauts sur 57 (graines 17, 42, 73). Deux causes :

1. **Seuil fixé par une seule image.** Avec α = 5 % et 20 images, le seuil B3 est le score maximal. Avec l'α = 10 % du protocole actuel, les mêmes scores archivés donnent 5, 16 et 51 défauts sur 57 : mieux, mais insuffisant pour les graines 17 et 42.
2. **B2 amplifie des canaux presque constants.** B2a multiplie chaque canal par σ source / σ cible. Si un canal ne varie presque pas dans les images de B2, ce facteur explose. Cette cause est mesurée sur des grilles synthétiques, pas encore sur les vraies : avec une image pour B2, un seul canal sur 1 024 fait jusqu'à 93 % du score d'une image normale.

**Correction dans la démo.** Le facteur de B2 est limité à 2 (case cochée par défaut ; la décocher rend la B2a du protocole). À partir de 30 images cibles, B3 en garde au moins 20. L'application nomme l'image qui fixe le seuil et prévient s'il dépasse 1,5 fois le score médian.

Grilles synthétiques, luminosité aux niveaux 0 et 3, trois tirages de B2, 20 images pour B3. Totaux sur 60 défauts et 60 normales :

| Images pour B2 | B2a : défauts détectés / fausses alarmes | B2 limitée : défauts détectés / fausses alarmes |
|---|---|---|
| 1 | 9 / 4 | 60 / 8 |
| 5 | 60 / 0 | 60 / 0 |
| 10 | 60 / 1 | 60 / 1 |

Ce sont 10 pièces défectueuses et 10 normales, revues à chaque niveau et à chaque tirage : les 60 cas ne sont pas indépendants.

Gamma, contraste, ombrage et température, sévérité 3, trois tirages de B2, 10 images pour B3. Totaux sur 96 défauts et 96 normales (8 pièces de chaque, non indépendants) :

| Images pour B2 | B2a : défauts détectés / fausses alarmes | B2 limitée : défauts détectés / fausses alarmes |
|---|---|---|
| 1 | 20 / 5 | 92 / 7 |
| 2 | 16 / 5 | 92 / 6 |
| 5 | 70 / 6 | 96 / 4 |
| 10 | 88 / 2 | 96 / 2 |

Avec 10 images, la seule panne de la B2a vient de la température : un tirage sur trois ne détecte aucun des 8 défauts. La limite les retrouve tous.

« B3 seul », avec 20 images, détecte tout sans fausse alarme sur ces grilles : B2 n'y apporte rien, elle peut seulement nuire.

**Minimum conseillé pour B2 : 5 images.** Avec une seule, l'échec reste possible même avec la limite : dans la page (gamma, sévérité 2, 12 images en mémoire, 10 images cibles), LightShift manque 2 défauts sur 4, et « B3 seul » aucun. L'application prévient en dessous de 5 images.

**Ce qui n'est pas prouvé.** La limite de 2 a été choisie sur ces images synthétiques, parmi 2, 3, 5 et 10. Son effet sur la vraie catégorie grid n'est pas mesuré. En v1, la panne existait même avec 20 images pour B2 ; les grilles synthétiques ne la reproduisent qu'avec 10 images et la température de couleur. Cette variante ne fait pas partie du protocole : l'adopter demande l'accord de l'encadrant, puis la sélection sur VisA.

## Séparation des données

Une image est identifiée par le SHA-256 de ses pixels décodés : renommer un fichier ne trompe pas le contrôle. Les groupes mémoire, calibration, test, B2 et B3 cible doivent être disjoints. Une photo recompressée ou recadrée est vue comme une autre image, et deux photos de la même pièce ne sont pas détectées : l'utilisateur doit y veiller.

## Tests

```powershell
$env:PYTHONPATH = "src"
D:\LightShift-demo\venv\Scripts\python.exe -m unittest tests.test_streamlit_demo -v
```

Dans `.venv`, sans Streamlit, le test de la page est ignoré et les autres s'exécutent.

## Mesures du 2027-01-01

Images synthétiques 320 × 320, processeur Ryzen 5 PRO 5650U, sans GPU.

| Images en mémoire | Construction | Pic de mémoire vive | Patches mémorisés | Calibration (20 images) | `predict()` médiane / p95 |
|---|---|---|---|---|---|
| 30 | 8,9 s | 1,04 Gio | 235 | 5,2 s | 0,254 s / 0,265 s |
| 150 | 62,0 s | 1,81 Gio | 1 176 | 5,4 s | 0,255 s / 0,270 s |

Chargement du modèle : 1,6 s. Une comparaison de l'étape 5 (20 images cibles, 8 images de test, 4 niveaux) prend 34 s. Le surcoût de B2 est d'environ 15 à 20 ms par image.

Ces mesures, faites avant l'ajout de l'étape 5 pour le tableau, excluent la mémoire du serveur Streamlit. Elles ne disent rien de la qualité de détection sur de vraies pièces.

## Limites

- Seul le carré central est analysé (Resize 256, CenterCrop 224) : un défaut au bord n'est pas vu.
- La garantie de B3 est une moyenne sur les tirages de calibration, pour des images échangeables. Elle ne tient plus si l'éclairage, le cadrage ou le produit change entre la calibration et le test.
- La heatmap est indicative et lissée : son maximum peut être plus bas que le score.
- La mémoire est limitée à 150 images pour ménager la mémoire vive. Ce n'est pas un réglage scientifique.
- L'éclairage de l'étape 5 est simulé sur des photos prises sous l'éclairage de référence. Ce n'est pas un vrai changement de lampe.
- B1 et les métriques (AUROC, F1, précision, rappel) sont absents de cette version.
- L'application appelle le code Python directement. L'API FastAPI (`/predict`, `/calibrate`, `/health`, `/metrics`) existe à part et ne sert que le modèle factice pour l'instant.
