# Registre des expériences

Seules les expériences réellement exécutées figurent ici. « Réel » : vraies photos. « Synthétique » : images fabriquées, qui
vérifient le logiciel et non la performance.

| N° | Date | Expérience | Images | Valeur | Résultats |
|---|---|---|---|---|---|
| E1 | 2026 | v1 : 4 luminosités, 3 catégories, 3 graines | Réel, MVTec AD | Exploratoire, ancien protocole | [multicategory](../../results/multicategory/), [pixel](../../results/pixel/) |
| E2 | 2026 | v1 : banc compact `bottle`, 1 graine | Réel, MVTec AD | Exploratoire ; **B1 invalide** (banque contenant la famille testée) | [compact](../../results/compact/) |
| E3 | 2026 | v1 : sensibilité du seuil sur `grid` | Réel, MVTec AD | Exploratoire, échec de B2+B3 documenté | [grid_sensitivity](../../results/grid_sensitivity/) |
| E4 | 29 déc. 2026 | Reproduction de PatchCore | Réel, MVTec AD | `screw` hors du ± 1 du sujet | [gate.json](../../results/reproduction/gate.json) |
| E5 | 29 déc. 2026 | Diagnostic de `screw` | Réel, MVTec AD | Diagnostic | [rapport](../archives/jalons/MILESTONE2_DIAGNOSTIC_SCREW.md) |
| E6 | 30 déc. 2026 – 1er janv. 2027 | QR3 à QR6, ablations | Synthétique | Vérification du logiciel | [VERIFICATION.md](../VERIFICATION.md) |
| **E7** | 1er janv. 2027 | **B1, B2, B3 sous 18 conditions, 4 objets** | **Réel, VisA** | **Exploratoire, éclairages simulés** | [rapport](../RAPPORT_VISA_EXPLORATOIRE.md), [tableaux](../../results/visa_exploratoire/) |
| E8 | 1er janv. 2027 | Bouteille de démonstration : PatchCore, B3, B2b+B3, B2a+B3 sous 15 éclairages | Réel, MVTec AD `bottle` | Démonstration, objet **choisi parce qu'il marche bien**, hors protocole gelé, déjà utilisé en v1. À déclarer dans tout enregistrement OSF | [tableau](../../results/demo_bouteille/) |

## E7 en détail

| Élément | Valeur |
|---|---|
| Commande | `python experiments/visa_exploratory.py --object <objet>` puis `experiments/visa_exploratory_report.py` |
| Code au moment du calcul | Non commité, sur la base du commit `85a41e4` ; enregistré ensuite avec ce registre |
| Machine | Processeur AMD Ryzen 5 PRO 5650U, sans carte graphique ; environ 45 min par objet |
| Graine | 0 |
| Écarts au protocole v2.2 | Banque de 150 images, B1 allégée, une seule graine, λ de B2c non choisi, une variante ajoutée (B2a bornée) |
| Autorisation | Demande de l'étudiant, délégation de l'encadrant rapportée oralement ; ni D16 ni D19 |
| Validation | L'étudiant rapporte, le 1er janvier 2027, que l'encadrant a validé le travail réalisé. Pas de document écrit au dossier |

## Expériences prévues, non exécutées

QR4 et taille de la banque sur VisA, autres graines, pilote officiel, éclairage réel, comparateurs externes.
