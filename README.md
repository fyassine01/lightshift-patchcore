# LightShift-PatchCore

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Wide_ResNet_50_2-EE4C2C?logo=pytorch&logoColor=white)
![Statut](https://img.shields.io/badge/statut-r%C3%A9sultats_exploratoires-f2a600)

Détecter les défauts de pièces industrielles quand l'éclairage change, sans réentraîner le modèle.

**Équipe : Abdelbari BENOUARRAK, Yassine FARAH et Saad BENHAIMER.**

LightShift ajoute trois briques à PatchCore : **B1** (banque d'images normales augmentée), **B2** (alignement des
caractéristiques) et **B3** (seuil recalculé avec quelques images normales du nouvel éclairage).

## Résultat principal

Quatre objets réels de VisA, 15 éclairages simulés, 1er janvier 2027. Étude **exploratoire**.

| Méthode | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| PatchCore | 67 % | 97 % |
| **B3 seul** | **11 %** | **81 %** |
| B1+B3 | 10 % | 82 % |
| B2a bornée + B3 | 10 % | 80 % |
| B2b+B3 | 9 % | 78 % |

![Fausses alarmes et défauts trouvés par méthode](results/visa_exploratoire/methodes.png)

- Quand l'éclairage change, c'est surtout **le seuil** de PatchCore qui devient faux.
- **B3 apporte l'essentiel du gain**, mais il fait manquer plus de défauts.
- En moyenne, aucune variante de B1 ou de B2 ne trouve nettement plus de défauts que B3 seul.

Détails et limites : [rapport VisA](docs/RAPPORT_VISA_EXPLORATOIRE.md) · [tous les chiffres](docs/CHIFFRES_CLES.md)

## Démarrer

Nouveau sur le projet : lire [START_HERE.md](START_HERE.md).

**Interface Streamlit** (démonstration sur vos images et résultats sur de vraies images) :

```powershell
scripts\Lancer_Streamlit.cmd
```

Son environnement Python est séparé : [installation](docs/STREAMLIT_DEMO.md).

**API et page web** :

```powershell
.venv\Scripts\python -m uvicorn app.api_v2:app --host 127.0.0.1 --port 8000
```

Par défaut, l'API sert un modèle factice sur des images synthétiques. Pour le vrai WideResNet-50, voir le
[guide technique](docs/ENGINEERING_GUIDE.md), section 6.

**Tests** :

```powershell
.venv\Scripts\python -m unittest discover -s tests -t .
```

## Avancement par phase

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
| `src/lightshift/` | Code du projet : PatchCore, B1, B2, B3, métriques, service |
| `experiments/` | Scripts des expériences |
| `results/` | Tableaux et graphiques, un dossier par étude |
| `app/` | API, pages web et interface Streamlit |
| `tests/` | Tests automatiques |
| `configs/` | Protocole gelé et réglages |
| `docs/` | [Phases](docs/phases/), [registre des expériences](docs/experiments/REGISTRE.md), [présentation](docs/presentation/) et rapports |

Sommaires : [résultats](results/README.md) · [documentation](docs/README.md) · [rôle de chaque dossier](docs/ORGANISATION_DU_DEPOT.md).

## Anciens résultats, données et sources

- La première livraison (`bottle`, `grid`, `transistor`, ancien protocole) est archivée : [LIVRAISON_V1.md](docs/archives/v1/LIVRAISON_V1.md).
  Ses chiffres ne se mélangent pas avec ceux ci-dessus.
- Les jeux de données ne sont pas dans ce dépôt. MVTec AD est sous licence CC BY-NC-SA 4.0 (usage non commercial), VisA sous
  CC BY 4.0.
- L'organisation par phases s'inspire du projet de Zakaria,
  [zakaria179/lightshift-patchcore](https://github.com/zakaria179/lightshift-patchcore). Aucun code n'en a été copié.
