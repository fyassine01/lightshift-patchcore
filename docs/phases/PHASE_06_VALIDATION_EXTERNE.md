# Phase 6 : validation externe

**But.** Vérifier les conclusions sous de **vrais** changements d'éclairage.

**État. Non commencée.** Tous les éclairages testés jusqu'ici sont calculés par ordinateur à partir des mêmes photos.

| Piste | État |
|---|---|
| M2AD (plusieurs éclairages réels) | Protocole écrit ; images absentes de ce PC (environ 164 Go) |
| MVTec AD 2 | Données absentes ; choix de l'encadrant attendu |
| Photos prises par l'équipe | À faire. L'interface Streamlit permet déjà de les tester |

**Essai simple proposé.** Photographier une même pièce sous deux lampes : environ 50 photos normales sous la première
(banque et seuil d'origine), puis 30 photos normales et quelques pièces défectueuses sous la seconde. Ce serait un essai
illustratif, pas une validation officielle.

**Ce qui bloque.** Les données, l'accord écrit de l'encadrant (D16) et l'enregistrement OSF (D19).

**Fichiers.** `src/lightshift/m2ad.py`, [protocole](../PROTOCOL.md).
