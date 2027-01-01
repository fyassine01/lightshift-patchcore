# Phase 4 : B3, seuil conforme

**But.** Recalculer le seuil avec quelques images normales du nouvel éclairage, pour viser 10 % de fausses alarmes.

**Règle.** On trie les n scores normaux du plus petit au plus grand et on prend le k-ième, avec k = ⌈(n + 1)(1 − α)⌉. Il faut au
moins 9 images pour α = 10 %. Une image est défectueuse si son score est strictement supérieur au seuil.

**État.** Étude exploratoire faite avec 20 images, 200 tirages.

| | PatchCore | B3 |
|---|---:|---:|
| Fausses alarmes | 66,8 % | 10,6 % |
| Défauts trouvés | 96,9 % | 80,8 % |

- La garantie vaut **en moyenne** sur les tirages de calibration et suppose des images comparables. Sur `pcb1`, on mesure 14 %.
- Sous l'ombre la plus forte, B3 seul ne trouve plus que 59 % des défauts.

**Ce qui manque.** QR4 sur vraies images : que se passe-t-il avec 10, 30 ou 50 images ?

**Fichiers.** `src/lightshift/conformal.py`, `src/lightshift/methods/threshold.py`, [protocole](../PROTOCOL.md).
