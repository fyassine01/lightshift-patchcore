# Phase 3 : B2, alignement des caractéristiques

**But.** Ramener les caractéristiques du nouvel éclairage vers celles de l'éclairage d'origine.

**État.** Quatre variantes comparées sur 4 objets VisA (exploratoire), 15 éclairages modifiés.

| Variante | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| B2b sans B3 (aucune image cible) | 41,1 % | 93,9 % |
| B2b + B3 | 8,8 % | 78,3 % |
| B2a + B3 | 9,9 % | 72,7 % |
| B2a bornée + B3 | 9,8 % | 80,0 % |
| B2c + B3 | 9,1 % | 66,6 % |
| *Pour comparer : B3 seul* | *10,6 %* | *80,8 %* |

- Aligner ne suffit pas : sans B3, il reste 41 % de fausses alarmes avec B2b.
- B2a amplifie trop certains canaux presque constants. Limiter cette amplification à 2 fait gagner 6 à 8 points de défauts
  trouvés. Ce correctif est **hors protocole gelé**.
- B2 garde une bonne localisation du défaut au niveau 3 : AU-PRO de 0,89, contre 0,78 pour PatchCore.

**Ce qui manque.** Le choix officiel de la variante et la valeur de λ pour B2c, qui n'est ici qu'une valeur de démonstration.

**Fichiers.** `src/lightshift/methods/alignment.py`, [rapport](../RAPPORT_VISA_EXPLORATOIRE.md),
[décisions ouvertes](../DECISIONS_PENDING.md).
