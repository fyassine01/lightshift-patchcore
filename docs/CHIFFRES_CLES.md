# Chiffres clés

Source de chaque tableau : `results/visa_exploratoire/`. Étude exploratoire sur `candle`, `macaroni1`, `pcb1` et `pcb4`
(VisA), éclairages simulés, graine 0, 20 images cibles, α = 10 %.

## Moyenne sur 15 éclairages modifiés

| Méthode | AUROC | Fausses alarmes | Défauts trouvés | F1 |
|---|---:|---:|---:|---:|
| PatchCore | 0,931 | 66,8 % | 96,9 % | 0,654 |
| B3 | 0,931 | 10,6 % | 80,8 % | 0,809 |
| B1+B3 | 0,944 | 9,7 % | 82,0 % | 0,824 |
| B2a+B3 | 0,929 | 9,9 % | 72,7 % | 0,746 |
| B2a bornée + B3 | 0,953 | 9,8 % | 80,0 % | 0,807 |
| B2b+B3 | 0,944 | 8,8 % | 78,3 % | 0,804 |
| B2c+B3 | 0,919 | 9,1 % | 66,6 % | 0,706 |
| B1+B2b+B3 | 0,935 | 9,5 % | 79,2 % | 0,804 |

## Ce qu'on peut dire, ce qu'on ne peut pas dire

| On peut dire | On ne peut pas dire |
|---|---|
| « B3 ramène les fausses alarmes de 67 % à 11 % sur quatre objets, sous éclairage simulé » | « LightShift marche dans une usine » |
| « Le prix est de 16 points de défauts trouvés en moins » | « LightShift ne perd aucun défaut » |
| « B2a bornée aide sous l'ombre forte, à confirmer » | « B2 est meilleure que B3 » |
| « Étude exploratoire, avant l'enregistrement OSF » | « Résultats validés par l'encadrant » |

## Comparaison avec le projet de Zakaria

Chiffres de son dépôt (commit `e8fd7cd`), **mesurés sur d'autres données** : `bottle`, `cable` et `carpet` de MVTec AD, banque de
10 %, 27 décalages simulés, une graine. Nos chiffres : banque de 1 %, 15 éclairages.

| Méthode | Nous : fausses alarmes / défauts trouvés | Zakaria : fausses alarmes / défauts trouvés |
|---|---|---|
| PatchCore | 67 % / 97 % | 39 % / 97 % |
| B3 | 11 % / 81 % | 22 % / 95 % |
| B1+B3 | 10 % / 82 % | 24 % / 98 % |
| B2a+B3 | 10 % / 73 % | 26 % / 97 % |
| B2b+B3 | 9 % / 78 % | 14 % / 97 % |

- **Accord :** le seuil est le premier problème, B3 réduit fortement les fausses alarmes, et B2a ne fait pas mieux que B3 seul.
- **Désaccord :** B2b+B3 est sa meilleure méthode, pas la nôtre ; il garde 97 % des défauts, nous environ 80 %.
- Les protocoles diffèrent trop pour dire lequel a raison. Tester une banque de 10 % sur nos images dirait si sa taille
  explique une partie de l'écart.

Les anciens chiffres sur `bottle`, `grid` et `transistor` sont dans [LIVRAISON_V1.md](archives/v1/LIVRAISON_V1.md).
