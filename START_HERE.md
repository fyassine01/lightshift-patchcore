# Commencer ici

## Le projet en une minute

PatchCore apprend à quoi ressemble une pièce normale, puis signale ce qui s'en éloigne. Si la lumière de l'atelier change, il
prend des pièces normales pour des défauts. LightShift corrige ce problème sans réentraîner le réseau.

| Mot | Sens |
|---|---|
| Fausse alarme (FPR) | Pièce normale déclarée défectueuse |
| Défaut trouvé (rappel) | Pièce défectueuse bien signalée |
| Seuil | Score au-dessus duquel une pièce est déclarée défectueuse |
| B1 | Banque d'images normales enrichie avec d'autres éclairages |
| B2 | Caractéristiques ramenées vers l'éclairage d'origine. B2a utilise quelques images cibles, B2b aucune |
| B2a bornée | B2a dont l'amplification est limitée à 2 : correctif de ce projet, hors protocole gelé |
| B3 | Seuil recalculé avec des images normales du nouvel éclairage |

## Où trouver quoi

| Je veux… | Fichier |
|---|---|
| Comprendre le fonctionnement en un schéma | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Les chiffres à citer | [docs/CHIFFRES_CLES.md](docs/CHIFFRES_CLES.md) |
| Le rapport sur vraies images | [docs/RAPPORT_VISA_EXPLORATOIRE.md](docs/RAPPORT_VISA_EXPLORATOIRE.md) |
| L'état de chaque phase | [docs/phases/](docs/phases/) |
| Les tableaux et graphiques | [results/](results/README.md) |
| Tous les documents | [docs/](docs/README.md) |
| La liste des expériences | [docs/experiments/REGISTRE.md](docs/experiments/REGISTRE.md) |
| Préparer la soutenance | [docs/presentation/SLIDES_FR.md](docs/presentation/SLIDES_FR.md) et [QUESTIONS_JURY.md](docs/presentation/QUESTIONS_JURY.md) |
| Lancer l'interface | [docs/STREAMLIT_DEMO.md](docs/STREAMLIT_DEMO.md) |
| Lancer l'API | [docs/ENGINEERING_GUIDE.md](docs/ENGINEERING_GUIDE.md) |
| Les règles fixées à l'avance | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| Le sujet, exigence par exigence | [docs/TRACEABILITY_MATRIX.md](docs/TRACEABILITY_MATRIX.md) |

## Quatre règles à respecter

1. Toujours donner les fausses alarmes **et** les défauts trouvés ensemble.
2. Ne jamais mélanger trois sortes de résultats : anciens (v1), exploratoires (VisA) et tests sur images synthétiques.
3. Ne pas modifier `configs/protocol_v2.2.toml` : il est gelé.
4. Ne pas regarder les objets du pilote officiel (`cashew`, `chewinggum`, `fryum`, `pipe_fryum`) avant l'accord écrit de
   l'encadrant et l'enregistrement OSF.
