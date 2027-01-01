# LightShift sur de vraies images : étude exploratoire VisA

1er janvier 2027. Statut : **exploratoire**. Les images sont réelles, les changements d'éclairage sont simulés.

## Résumé

- Quand l'éclairage change, PatchCore rejette en moyenne **67 %** des pièces normales (13,5 % sous l'éclairage de référence).
- Recalculer le seuil avec 20 images normales (B3) ramène ce taux à **11 %**, pour une cible de 10 %. Le prix est réel :
  les défauts trouvés passent de **97 % à 81 %**.
- En moyenne sur les 15 éclairages, **aucune variante de B1 ou de B2 ne trouve nettement plus de défauts que B3 seul**.
- B1 et B2a bornée deviennent utiles quand le changement est fort. Sous l'ombre la plus forte, B2a bornée trouve 77 % des
  défauts contre 59 % pour B3 seul. Cet avantage vient surtout de deux objets sur quatre.
- B2 garde aussi une meilleure localisation du défaut : AU-PRO de 0,89 contre 0,78 pour PatchCore au niveau 3.

![Fausses alarmes et défauts trouvés par méthode](../results/visa_exploratoire/methodes.png)

## 1. Ce qui a été fait

| Élément | Choix, fixé avant le premier résultat |
|---|---|
| Objets | `candle`, `macaroni1`, `pcb1`, `pcb4` (VisA). Les quatre objets du pilote officiel n'ont pas été ouverts |
| Images par objet | 150 pour la banque, 20 pour le seuil source, 50 pour la cible ; test : 100 ou 101 normales et 60 défectueuses. Groupes disjoints |
| Modèle | WideResNet-50, `layer2` + `layer3`, coreset 1 %, k = 1, graine 0 |
| Éclairages | 5 familles × 3 niveaux, plus la référence ; flou et perspective au niveau 2 comme cas limites |
| Budget | 20 images normales cibles pour toute méthode avec B3. B2a et B2c : 10 pour la correction et 10 pour le seuil |
| Seuil | α = 10 %, 200 tirages de calibration |
| B1 | La banque ne contient jamais la famille testée. Version allégée : une seule augmentation par image |
| « B2a bornée » | B2a dont l'amplification par canal est limitée à 2. Correctif ajouté au projet, **hors protocole gelé** |

## 2. Résultats sur les 15 éclairages modifiés

Moyenne des quatre objets. « Écart avec B3 » : différence de défauts trouvés, avec un intervalle à 95 %.

| Méthode | AUROC | Fausses alarmes | Défauts trouvés | F1 | Écart avec B3 (points) |
|---|---:|---:|---:|---:|---:|
| PatchCore | 0,931 | 66,8 % | 96,9 % | 0,654 | +13,3 à +19,0 |
| **B3** | 0,931 | 10,6 % | 80,8 % | 0,809 | référence |
| B1+B3 | 0,944 | 9,7 % | **82,0 %** | 0,824 | −0,3 à +2,7 |
| B2a bornée + B3 | **0,953** | 9,8 % | 80,0 % | 0,807 | −2,1 à +0,4 |
| B1+B2b+B3 | 0,935 | 9,5 % | 79,2 % | 0,804 | −3,4 à +0,2 |
| B2b+B3 | 0,944 | **8,8 %** | 78,3 % | 0,804 | −4,2 à −1,0 |
| B2a+B3 | 0,929 | 9,9 % | 72,7 % | 0,746 | −9,6 à −6,7 |
| B2c+B3 | 0,919 | 9,1 % | 66,6 % | 0,706 | −16,0 à −12,4 |

Sans B3, B1 et B2b gardent 41 à 48 % de fausses alarmes : corriger les caractéristiques ne suffit pas, il faut aussi
recalculer le seuil.

Limiter l'amplification de B2a apporte 6 à 8 points de défauts trouvés par rapport à B2a, sans différence nette de fausses
alarmes. Ce gain, d'abord vu sur des images synthétiques, se retrouve donc sur de vraies images.

## 3. Effet de l'intensité du changement

![Résultats par famille et par niveau](../results/visa_exploratoire/familles.png)

Défauts trouvés en plus (+) ou en moins (−) par rapport à B3 seul, en points. Ces regroupements ont été choisis **après**
avoir vu les résultats : ce sont des pistes à confirmer, pas des preuves.

| Condition | B1+B3 | B2a bornée + B3 | B2b+B3 |
|---|---:|---:|---:|
| Référence | +1,1 (−1,5 à +3,8) | −2,6 (−3,6 à −1,6) | −2,2 (−4,0 à −0,4) |
| Tous les éclairages au niveau 3 | +4,0 (+2,1 à +5,8) | +3,3 (+1,6 à +5,0) | −1,6 (−3,8 à +0,6) |
| Ombre au niveau 3 | +17,8 (+12,6 à +23,0) | +18,3 (+13,9 à +23,0) | +13,1 (+8,4 à +17,9) |
| Flou (cas limite) | −4,1 (−8,8 à +0,5) | +20,9 (+15,6 à +26,2) | −15,6 (−21,4 à −9,9) |

Le gain de B2a bornée sous l'ombre forte varie beaucoup selon l'objet : +40 points sur `candle`, +28 sur `pcb1`, +6 sur
`macaroni1` et −1 sur `pcb4`.

## 4. Réponses provisoires aux questions de recherche

| Question | Réponse sur ces données |
|---|---|
| **QR1** : la dérive des caractéristiques annonce-t-elle la perte ? | Elle suit bien la hausse des fausses alarmes (corrélation de Spearman de 0,79 à 0,94 selon l'objet et la couche), mais mal la baisse d'AUROC (−0,02 à 0,71) |
| **QR2** : perte de classement ou de seuil ? | Surtout de seuil : 0,234 d'exactitude équilibrée perdue par le seuil, contre 0,024 par le classement |
| **QR3** : quelle brique aide ? | B3 apporte l'essentiel. B1 et B2a bornée aident surtout quand le changement est fort |
| **QR4** : combien d'images ? | Non étudiée ici : un seul budget, 20 images |
| **QR5** : quel coût ? | Sur ce PC, sans carte graphique : 231 à 258 ms par image pour WRN50, puis environ 20 ms pour le score |
| **QR6** : quelles limites ? | Flou et perspective : B3 seul ne trouve que 42 % et 38 % des défauts. B2a bornée remonte à 63 % sous le flou, mais aucune méthode avec B3 ne dépasse 39 % sous la perspective |

Localisation (AU-PRO à 0,30), moyenne des quatre objets :

| Méthode | Référence | Éclairages au niveau 3 |
|---|---:|---:|
| PatchCore | 0,894 | 0,783 |
| B1 | 0,884 | 0,805 |
| B2b | 0,897 | 0,887 |
| B2a bornée | 0,896 | 0,893 |

## 5. Ce que cette étude ne montre pas

- **Aucun éclairage réel** n'a été testé : les 15 conditions sont calculées à partir des mêmes photos.
- **Quatre objets et une seule graine.** Un test de Wilcoxon sur quatre objets ne peut pas descendre sous p = 0,125 :
  aucun test par objet n'est donc rapporté.
- Les intervalles rééchantillonnent les images de test. Ils ne couvrent ni un autre découpage, ni d'autres images de
  calibration, ni d'autres objets.
- La garantie de B3 porte sur une moyenne. Sur `pcb1`, le taux mesuré est de 14 % au lieu de 10 %.
- La banque est plus petite que dans le protocole (150 images au lieu de toutes les images restantes), et B1 est allégé.
- λ = 0,1 pour B2c est une valeur de démonstration : son mauvais résultat ne condamne pas la méthode.

## 6. Statut et validation

- L'étude a été lancée à la demande de l'étudiant, qui rapporte que l'encadrant délègue la validation des résultats à
  l'assistant (Claude). Le 1er janvier 2027, il rapporte aussi que l'encadrant a validé le travail réalisé. **Aucune
  confirmation écrite de l'encadrant ne figure au dossier.**
- Le protocole demandait cette confirmation (D16) et un enregistrement OSF (D19) avant toute vraie image. Ni l'un ni l'autre
  n'existe : l'étude **ne remplace pas** le pilote officiel. Tout enregistrement futur devra la mentionner.
- Elle ne choisit aucun réglage : `configs/visa_selection.json` n'a pas été créé, et le protocole gelé v2.2 est inchangé.

**À décider par l'encadrant :** confirmer la délégation par écrit, accepter ou non la règle de ± 2 points pour la reproduction
(`screw` est à −1,09), et dire si B2a bornée peut entrer dans une nouvelle version du protocole.

## 7. Source d'inspiration

L'ordre des étapes, le rappel affiché à côté des fausses alarmes, la combinaison B1+B2b+B3 et l'export du modèle pour l'API
s'inspirent du projet de Zakaria ([zakaria179/lightshift-patchcore](https://github.com/zakaria179/lightshift-patchcore),
commit `e8fd7cd`). Aucun code n'en a été copié. Ses chiffres portent sur MVTec AD avec un coreset de 10 % : ils ne sont pas
directement comparables à ceux-ci.

## 8. Reproduire

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python experiments\visa_exploratory.py --object pcb1          # environ 45 min par objet
.venv\Scripts\python experiments\visa_exploratory_report.py --pixel pcb1    # localisation
.venv\Scripts\python experiments\visa_exploratory_report.py                 # tableaux et graphiques
```

Tableaux complets : `results/visa_exploratoire/`. Images : VisA, Amazon, CC BY 4.0.
