# Organisation du dépôt

Pour le fonctionnement du projet, voir [ARCHITECTURE.md](ARCHITECTURE.md).

```text
lightshift-patchcore/
├── README.md            résultat principal et démarrage
├── START_HERE.md        première lecture
├── r.md                 consignes pour l'interface React
├── src/lightshift/      code du projet
├── experiments/         scripts des expériences
├── results/             tableaux et graphiques
├── app/                 API, pages web, interface Streamlit
├── configs/             protocole gelé et réglages
├── tests/               tests automatiques
├── docs/                documentation
├── scripts/             lanceurs et outils
├── artifacts/           modèle de la première livraison
├── notebooks/           exploration de la première livraison
└── docker/              recette de l'image (jamais construite)
```

## Code : `src/lightshift/`

| Élément | Rôle |
|---|---|
| `patchcore.py`, `reproduction.py` | PatchCore fidèle au code des auteurs et critère de reproduction |
| `methods/` | B1 (`invariant_bank.py`), B2 (`alignment.py`), B3 (`threshold.py`) et assemblage |
| `conformal.py` | Calcul du seuil conforme |
| `splits.py`, `shifts.py` | Groupes d'images disjoints et éclairages simulés |
| `metrics.py`, `secondary_metrics.py` | Mesures principales et secondaires |
| `pilot/` | Pilote officiel. Son accès aux vraies images est bloqué |
| `study/` | Études QR3 à QR6, sur images synthétiques |
| `service/` | API v2, calibrations enregistrées et surveillance |
| `config.py`, `paths.py`, `runlog.py`, `tracking.py` | Protocole actif, chemins et suivi des exécutions |
| `m2ad.py` | Règles prévues pour M2AD |
| `calibration.py`, `detector.py`, `imaging.py` | Code de la première livraison (v1) |

## Scripts : `experiments/`

| Script | Rôle |
|---|---|
| `visa_exploratory.py`, `visa_exploratory_report.py` | Étude VisA : calcul, puis tableaux et graphiques |
| `reproduce_patchcore.py` | Reproduction de PatchCore |
| `m3_*.py` | Pilote officiel |
| `bottle_demo_measure.py` | Mesures de la bouteille de démonstration |
| `next_study.py`, `decision_evidence.py`, `layer_bank_memory.py` | Études sur images synthétiques |
| Autres scripts | Surtout la première livraison ; voir [REPRODUIRE.md](REPRODUIRE.md) |

## Interfaces : `app/`

| Élément | Rôle |
|---|---|
| `streamlit_demo/` | Interface Streamlit : démonstration et résultats |
| `api_v2.py`, `static/v2/` | API v2 et sa page web |
| `service.py`, `static/inspection.html` | API de la première livraison |

## Autres dossiers

| Élément | Rôle |
|---|---|
| `results/` | [Sommaire des résultats](../results/README.md) |
| `docs/` | [Sommaire de la documentation](README.md) |
| `configs/` | `protocol_v2.2.toml` est gelé, avec son empreinte dans `protocol_v2.2.lock.json` |
| `tests/` | 30 modules, 497 tests, sans vraie image de jeu de données par défaut |
| `scripts/` | `Lancer_Streamlit.cmd` pour l'interface ; `prepare_bottle_demo.py` pour la bouteille ; outils de contrôle et de démonstration |
| `outputs/` | Calculs locaux, ignorés par Git |

Les jeux de données ne sont pas dans le dépôt.

## Branches

`main` contient tout le travail. Les branches `milestone-*` gardent la trace de chaque jalon ; leurs commits sont déjà dans
`main`.
