# Résultats

Un dossier par étude. Les groupes ci-dessous n'utilisent ni les mêmes images ni le même protocole : **ne pas comparer leurs
chiffres entre eux**.

## Résultats à citer

| Dossier | Étude | Images | Lecture |
|---|---|---|---|
| [visa_exploratoire/](visa_exploratoire/) | B1, B2 et B3 sous 15 éclairages simulés et 2 cas limites | VisA, 4 objets | [Rapport](../docs/RAPPORT_VISA_EXPLORATOIRE.md) |
| [reproduction/](reproduction/) | Reproduction de PatchCore | MVTec AD : `screw`, `pill`, `capsule` | [Rapport](../docs/MILESTONE2_FINAL_REPORT.md) |
| [diagnostics/](diagnostics/) | Recherche de l'écart sur `screw` | MVTec AD | [Rapport](../docs/archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md) |

Fichiers de `visa_exploratoire/` :

| Fichier | Contenu |
|---|---|
| `decalages.csv` | Moyenne par méthode sur les 15 éclairages modifiés |
| `autres_conditions.csv` | Référence, flou et perspective |
| `par_objet.csv` | Résultats de chaque objet |
| `par_famille.csv` | Résultats par famille d'éclairage et par niveau |
| `questions.json` | Mesures pour QR1, QR2 et QR5, et localisation (AU-PRO) |
| `methodes.png`, `familles.png` | Graphiques du rapport |

## Démonstration

| Dossier | Étude | Images | Lecture |
|---|---|---|---|
| [demo_bouteille/](demo_bouteille/) | Bouteille sous 15 éclairages simulés, une graine, 20 normales et 63 défauts | MVTec AD, `bottle` | **Exemple choisi parce qu'il marche bien.** Ne pas le présenter comme le résultat général |

## Première livraison (v1)

Ancien protocole, images MVTec AD. Résultats conservés pour l'historique, sans modification.

| Dossier | Étude |
|---|---|
| [pilot/](pilot/) | `bottle`, graine 42 |
| [multicategory/](multicategory/) | `bottle`, `grid` et `transistor`, plusieurs graines |
| [pixel/](pixel/) | Localisation des défauts |
| [grid_sensitivity/](grid_sensitivity/) | Sensibilité du seuil sur `grid` |
| [compact/](compact/) | Banc compact sur `bottle`. **B1 y est invalide** : sa banque contenait la famille testée |
| [stats/](stats/) | Tests statistiques, dérive et liste des exécutions MLflow |

## Contrôles techniques

| Dossier | Contenu |
|---|---|
| [datasets/](datasets/) | Contrôle des copies locales de MVTec AD et VisA |
| [patchcore_reference/](patchcore_reference/) | Comparaison avec le code des auteurs, sur des images factices |
| [m2ad_metadata/](m2ad_metadata/) | Liste des fichiers de M2AD ; aucune image utilisée |
