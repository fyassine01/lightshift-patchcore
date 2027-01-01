# Questions probables du jury

**Votre méthode est-elle meilleure que PatchCore ?**
Oui pour les fausses alarmes : 11 % au lieu de 67 %. Non pour les défauts trouvés : 81 % au lieu de 97 %. Mais avec 67 % de fausses
alarmes, PatchCore est difficile à utiliser tel quel.

**Pourquoi manquez-vous plus de défauts ?**
Parce que le seuil monte. PatchCore trouvait presque tout en rejetant presque tout.

**À quoi servent B1 et B2 si B3 suffit ?**
En moyenne, elles n'apportent pas de gain net. Elles semblent utiles sous un changement fort, et B2 localise mieux le défaut.

**Les éclairages sont-ils réels ?**
Non. Les photos sont réelles, les changements de lumière sont calculés. C'est notre principale limite.

**Pourquoi 20 images et α = 10 % ?**
α = 10 % veut dire que l'on vise au plus 10 % de fausses alarmes en moyenne. Il faut au moins 9 images pour calculer ce seuil ; 20 est
le budget principal fixé dans notre protocole.

**B3 garantit-il 10 % de fausses alarmes ?**
En moyenne sur les tirages, et si les images de calibration ressemblent aux images testées. Pas pour chaque cas : sur `pcb1`, nous
mesurons 14 %.

**Qu'est-ce que B2a bornée ?**
B2a multiplie chaque canal par un facteur. Quand un canal est presque constant, ce facteur peut devenir énorme. Nous le limitons à 2.
Cette valeur a été choisie sur des images synthétiques, et elle est hors de notre protocole gelé.

**Avez-vous reproduit PatchCore ?**
Sur trois catégories. `pill` et `capsule` sont à moins de 1 point ; `screw` est à −1,09, juste hors de la tolérance du sujet.

**Pourquoi vos résultats diffèrent-ils de ceux de Zakaria ?**
Les images, la taille de la banque et les niveaux d'éclairage sont différents. Nous sommes d'accord sur le rôle du seuil, pas sur la
meilleure variante.

**Qui a validé ces résultats ?**
Les calculs sont contrôlés par des tests automatiques. L'accord écrit de l'encadrant et l'enregistrement OSF manquent encore : nous
présentons donc cette étude comme exploratoire.

**Avez-vous utilisé une IA ?**
Oui, un assistant (Claude) a aidé à écrire le code, lancer les calculs et rédiger les documents. Préparez-vous à expliquer chaque
étape vous-mêmes.

**Que feriez-vous ensuite ?**
Tester de vraies lampes, d'autres graines, d'autres nombres d'images cibles et une banque plus grande.
