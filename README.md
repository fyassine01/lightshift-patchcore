# LightShift-PatchCore

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Wide_ResNet_50_2-EE4C2C?logo=pytorch&logoColor=white)
![Statut](https://img.shields.io/badge/statut-r%C3%A9sultats_exploratoires-f2a600)

**Détecter les défauts de pièces industrielles quand l'éclairage change, sans réentraîner le modèle.**

Équipe : Abdelbari BENOUARRAK, Yassine FARAH et Saad BENHAIMER.

## Le problème et notre réponse

PatchCore apprend à quoi ressemble une pièce normale, puis signale ce qui s'en éloigne. Si la lumière de l'atelier change, il
prend beaucoup de pièces normales pour des défauts. LightShift ajoute trois briques :

| Brique | Ce qu'elle fait | Photos du nouvel éclairage |
|---|---|---|
| **B1** | Enrichit la mémoire avec d'autres éclairages simulés | Aucune |
| **B2** | Ramène les mesures de l'image vers l'éclairage d'origine | Quelques normales (B2a) ou aucune (B2b) |
| **B3** | Recalcule le seuil de décision | Des normales, 9 au minimum |

## Architecture

![Architecture : construire, recalibrer, inspecter](docs/architecture/architecture.svg)

Le réseau WideResNet-50 n'est jamais réentraîné. Détail des modules et des interfaces :
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Résultats

Les éclairages sont **simulés par ordinateur** sur de vraies photos : moyenne sur 15 éclairages modifiés. Les deux tableaux
n'utilisent ni les mêmes images ni le même nombre de photos, ils ne se comparent pas entre eux.

### Démonstration : la bouteille

MVTec AD, `bottle`, 20 normales et 63 défauts. C'est un **exemple choisi parce qu'il marche bien**, pas le résultat général.

| Méthode | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| PatchCore | 88 % | 100 % |
| **B3 seul** | **8 %** | **93 %** |
| B2b + B3 | 10 % | 95 % |
| **B2a + B3** | **9 %** | **97 %** |

Cas le plus difficile : l'ombre forte, où B3 seul ne trouve que 38 défauts sur 63.
[Tableau complet](results/demo_bouteille/eclairages.csv)

### Étude générale : quatre objets VisA

`candle`, `macaroni1`, `pcb1` et `pcb4`. Étude **exploratoire**, avec une seule graine.

| Méthode | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| PatchCore | 67 % | 97 % |
| **B3 seul** | **11 %** | **81 %** |
| B1 + B3 | 10 % | 82 % |
| B2a bornée + B3 | 10 % | 80 % |
| B2b + B3 | 9 % | 78 % |

![Fausses alarmes et défauts trouvés par méthode](results/visa_exploratoire/methodes.png)

### Ce qu'il faut retenir

- Quand l'éclairage change, c'est surtout **le seuil** de PatchCore qui devient faux.
- **B3 apporte l'essentiel du gain**, mais il fait manquer plus de défauts.
- Le résultat dépend de l'objet : B3 trouve 97 % des défauts sur `pcb4`, mais environ 75 % sur les trois autres objets.
- Sur VisA, aucune variante de B1 ou de B2 ne trouve nettement plus de défauts que B3 seul.

Détails : [rapport VisA](docs/RAPPORT_VISA_EXPLORATOIRE.md) · [tous les chiffres](docs/CHIFFRES_CLES.md)

## Démarrer

Nouveau sur le projet : lire [START_HERE.md](START_HERE.md). Installation : [guide technique](docs/ENGINEERING_GUIDE.md), section 2.

**Interface Streamlit**, sur vos propres photos ([installation](docs/STREAMLIT_DEMO.md)) :

```powershell
scripts\Lancer_Streamlit.cmd
```

**API et page web**, avec un modèle factice :

```powershell
.venv\Scripts\python -m uvicorn app.api_v2:app --host 127.0.0.1 --port 8000
```

**API avec le vrai modèle, sur la bouteille.** Il faut MVTec AD sur l'ordinateur ; les photos créées restent hors du dépôt.

```powershell
.venv\Scripts\python scripts\prepare_bottle_demo.py --photos D:\LightShift-demo\photos_react\bottle
$env:LIGHTSHIFT_MODEL = "patchcore"
$env:LIGHTSHIFT_BANK_ARTIFACT = "outputs\artifacts\bottle.npz"
$env:LIGHTSHIFT_API_TOKEN = "<votre mot de passe>"
.venv\Scripts\python -m uvicorn app.api_v2:app --host 127.0.0.1 --port 8000
```

**Tests** :

```powershell
.venv\Scripts\python -m unittest discover -s tests -t .
```

## Avancement

| Phase | Contenu | État |
|---|---|---|
| [1](docs/phases/PHASE_01_REFERENCE.md) | PatchCore de référence | Reproduit sur 3 catégories MVTec AD ; `screw` est à −1,09 point, hors du ± 1 du sujet |
| [2](docs/phases/PHASE_02_DECALAGES.md) | Changements d'éclairage simulés (QR1, QR2) | Étude exploratoire faite ; pilote officiel bloqué |
| [3](docs/phases/PHASE_03_B2_ALIGNEMENT.md) | B2, alignement | Étude exploratoire faite |
| [4](docs/phases/PHASE_04_B3_CALIBRATION.md) | B3, seuil conforme | Étude exploratoire faite ; QR4 à faire sur vraies images |
| [5](docs/phases/PHASE_05_B1_ABLATIONS.md) | B1 et ablations | B1 testée en version allégée ; ablations à faire sur vraies images |
| [6](docs/phases/PHASE_06_VALIDATION_EXTERNE.md) | Éclairage réel, validation externe | **Non commencée** |
| [7](docs/phases/PHASE_07_LIVRAISON.md) | API, interfaces, rapport, présentation | En cours ; image Docker jamais construite |

**Le projet n'est pas terminé.** Il manque notamment l'accord écrit de l'encadrant, l'enregistrement OSF, un vrai changement
d'éclairage et la reproduction par une autre équipe. Liste complète : [travail restant](docs/REMAINING_WORK_PLAN.md).

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `src/lightshift/` | Code du projet : PatchCore, B1, B2, B3, mesures, service |
| `app/` | Interface Streamlit, API et page web |
| `experiments/` | Scripts des expériences |
| `results/` | [Tableaux et graphiques](results/README.md), un dossier par étude |
| `docs/` | [Documentation](docs/README.md) : architecture, phases, rapports, présentation |
| `configs/` | Protocole gelé et réglages |
| `tests/` | Tests automatiques |
| `scripts/` | Lanceurs et outils |
| `r.md` | [Consignes](r.md) pour construire une interface React, pas encore construite |

Rôle de chaque fichier : [ORGANISATION_DU_DEPOT.md](docs/ORGANISATION_DU_DEPOT.md).

## Données et anciens résultats

- Aucune photo des jeux de données n'est dans ce dépôt. MVTec AD est sous licence CC BY-NC-SA 4.0 (usage non commercial),
  VisA sous CC BY 4.0.
- La première livraison (`bottle`, `grid`, `transistor`, ancien protocole) est archivée :
  [LIVRAISON_V1.md](docs/archives/v1/LIVRAISON_V1.md). Ses chiffres ne se mélangent pas avec ceux ci-dessus.
