# LightShift-PatchCore · Guide pratique des étapes 1 à 9

**Équipe** · Abdelbari BENOUARRAK, Yassine FARAH et Saad BENHAIMER  
**Archive pédagogique du jalon intermédiaire (9 décembre 2026)** · *Pour l’état final complet du projet et des chemins, consulter [`../README.md`](../../../README.md) et [`AVANCEMENT.md`](AVANCEMENT.md).*

## Contexte de ce guide

Ce guide explique pas à pas la construction du pilote (`bottle`, étapes 1 à 8) et sa première généralisation multi-catégories (`grid` et `transistor`, étape 9). Les étapes ultérieures (sensibilité B2/B3, localisation AU-PRO, banc compact B1/CORAL/PaDiM/Sinkhorn, API FastAPI et rapport PDF) ont été finalisées depuis et sont documentées dans [`REPRODUIRE.md`](../../REPRODUIRE.md).

Pour comprendre le projet, suis une bouteille saine photographiée sous une lampe moins puissante. Son état physique est identique, mais certaines régions de l’image deviennent plus différentes des exemples sains mémorisés. Deux questions se posent alors. Les bouteilles défectueuses obtiennent-elles toujours des scores plus élevés que les saines ? Et le seuil d’alarme choisi sous la lampe d’origine fonctionne-t-il encore ? L’AUROC répond à la première question. Les fausses alertes et les défauts manqués répondent à la seconde.

## Étape 1 — Comprendre les images et les masques

**Ouvre** `notebooks/LightShift_01.ipynb`, au début du notebook. Dans MVTec AD, `bottle/train/good` contient 209 bouteilles saines. Le test officiel en contient 83, dont 20 saines et 63 défectueuses. Le dossier parent d’une image indique le type de défaut. Par exemple, `test/broken_large/000.png` désigne une bouteille avec une grande cassure. Le masque correspondant, `ground_truth/broken_large/000_mask.png`, indique où se trouve le défaut.

## Étape 2 — Donner un rôle précis à chaque image saine

Le notebook trie les chemins, les mélange avec la graine 42 et enregistre le découpage dans `artifacts/splits/bottle_splits_seed42.csv`. La répartition se fait avant l’assombrissement. Ainsi, si une photo est réservée au calcul du seuil, sa version sombre garde le même rôle.

| Groupe | Images disponibles | Utilisation réelle |
|---|---:|---|
| `bank` | 89 | Construire la référence de normalité |
| `source_cal` | 20 | Fixer le seuil sous la lumière d’origine |
| `target_b2_pool` | 50 | En sélectionner 20 pour estimer l’effet de la nouvelle lumière sur les caractéristiques |
| `target_b3_pool` | 50 | En sélectionner 20 autres pour recalibrer le seuil |

## Étape 3 — Construire la banque mémoire de PatchCore

Chaque image est redimensionnée à 224 × 224 pixels et normalisée. Un Wide ResNet-50-2 préentraîné et gelé extrait les caractéristiques des couches `layer2` et `layer3`. Une image produit ainsi **28 × 28 = 784 positions**, chacune décrite par 1 536 nombres. Sur les 69 776 vecteurs candidats des 89 images saines, la sélection k-Center garde 1 %, soit **697 représentants** (`artifacts/models/bottle_bank.npy`).

## Étape 4 — Passer d’un patch à une décision sur la bouteille

```python
score = float(cdist(patches, bank).min(axis=1).max())
```

La règle finale est `score > seuil`. Sur les bouteilles, le seuil source vaut environ **1,975**. Sous l’éclairage d’origine, la référence accepte les 20 bouteilles saines et détecte les 63 défauts.

## Étape 5 — Assombrir les mêmes images et mesurer la dérive

Le notebook applique un facteur de luminosité de 1,0, 0,8, 0,6 ou 0,4 avant l’extraction des caractéristiques. Sur les bouteilles à 0,6, avec le seuil source, les 83 images déclenchent une alarme (AUROC = 0,966, F1 = 0,863 mais 20/20 fausses alertes).

## Étape 6 — B3 : recalibrer le seuil

B3 utilise 20 photos saines réservées, transformées avec le même facteur de luminosité que le futur test, et choisit le rang `ceil((n + 1) × (1 − alpha))` (`cutoff` dans `src/lightshift/calibration.py`). Pour `n = 20` et `alpha = 0,05`, le seuil est le maximum des 20 scores sains.

## Étape 7 — B2 : aligner les caractéristiques avant de calculer les distances

```text
valeur_alignée = (valeur − moyenne_cible) × (écart_type_source / écart_type_cible) + moyenne_source
```

À 0,6 sur les bouteilles, l’AUROC monte de 0,966 à 0,986, mais les 20 bouteilles saines dépassent encore le seuil source.

## Étape 8 — B2+B3 : calibrer le seuil dans l’espace aligné

Lire `calibrate_aligned` dans `experiments/step08_calibration.py`, `cutoff` dans `src/lightshift/calibration.py` et `compare` dans `experiments/evaluate_pilot.py`. Les fichiers du pilote sont regroupés dans `results/pilot/`.

| Bouteilles, luminosité 0,6 | Seuil | AUROC | Fausses alertes / 20 | Défauts manqués / 63 | F1 |
|---|---:|---:|---:|---:|---:|
| Référence | 1,975 | 0,966 | 20 | 0 | 0,863 |
| B3 | 2,463 | 0,966 | 2 | 3 | 0,960 |
| B2 | 1,975 | 0,986 | 20 | 0 | 0,863 |
| B2+B3 | 2,522 | 0,986 | 1 | 3 | 0,968 |

## Étape 9 — Vérifier si le résultat se généralise

Dans `experiments/validate_categories.py`, la fonction `run` reconstruit une banque propre à chaque catégorie et enregistre les sorties dans `results/multicategory/`. `experiments/summarize_categories.py` vérifie toutes les décisions et génère `results/multicategory/multicategory_summary.csv` ainsi que `results/multicategory/recall_by_defect.csv`.

## Refaire les vérifications depuis la racine du dépôt

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -t . -v
.\.venv\Scripts\python experiments/evaluate_pilot.py
.\.venv\Scripts\python experiments/summarize_categories.py
```
