# Présentation : 10 diapositives, environ 12 minutes

Chaque diapositive donne le texte à afficher, le visuel et ce qu'il faut dire. Les chiffres viennent de
[CHIFFRES_CLES.md](../CHIFFRES_CLES.md).

## 1. LightShift-PatchCore
- **Afficher :** Détecter les défauts quand la lumière change, sans réentraîner. Noms de l'équipe.
- **Dire :** « Nous étudions un détecteur de défauts connu, PatchCore, quand l'éclairage de l'atelier change. »

## 2. Le problème
- **Afficher :** Une lampe plus faible, et 67 % des pièces normales sont rejetées.
- **Visuel :** la même pièce, éclairage normal puis sombre (image synthétique ou VisA).
- **Dire :** « PatchCore n'a vu que des pièces normales bien éclairées. Une pièce normale mal éclairée lui paraît anormale. »

## 3. Comment marche PatchCore
- **Afficher :** image → WideResNet-50 → comparaison avec une banque de morceaux normaux → score → seuil.
- **Dire :** « Le score mesure l'écart avec ce qui est normal. Au-dessus du seuil, la pièce est déclarée défectueuse. »

## 4. Nos trois briques
- **Afficher :** B1 enrichit la banque. B2 corrige les caractéristiques. B3 recalcule le seuil.
- **Dire :** « Aucune ne réentraîne le réseau. B3 demande 20 images normales du nouvel éclairage. »

## 5. Comment nous avons testé
- **Afficher :** 4 objets réels VisA, 15 éclairages simulés, même budget de 20 images, images séparées entre banque, seuil et test.
- **Dire :** « C'est une étude exploratoire : les images sont vraies, mais les éclairages sont simulés. »

## 6. Résultat principal
- **Afficher :** fausses alarmes 67 % → 11 %. Défauts trouvés 97 % → 81 %.
- **Visuel :** `results/visa_exploratoire/methodes.png`
- **Dire :** « Le seuil était le vrai problème. Le recalculer corrige les fausses alarmes, mais nous manquons plus de défauts. »

## 7. Et B1, B2 ?
- **Afficher :** pas de gain net en moyenne. Utiles quand le changement est fort.
- **Visuel :** `results/visa_exploratoire/familles.png`, colonne « Ombre ».
- **Dire :** « Sous l'ombre la plus forte, B2a bornée trouve 77 % des défauts, contre 59 % pour B3 seul. Nous l'avons remarqué après
  coup, et cela vient surtout de deux objets : c'est à confirmer. »

## 8. Un échec compris
- **Afficher :** sur `grid`, notre première version faisait tomber le F1 de 0,853 à 0,273.
- **Dire :** « Une seule image fixait le seuil. Et sur des grilles synthétiques, B2a amplifiait trop certains canaux. Nous avons limité
  cette amplification. Le gain se retrouve sur VisA, mais nous ne l'avons pas encore vérifié sur la vraie `grid`. »

## 9. Démonstration
- **Faire :** lancer `scripts\Lancer_Streamlit.cmd` **avant** la soutenance. Montrer la comparaison sous une ombre de niveau 3, puis
  l'onglet « Résultats sur de vraies images ».
- **Secours :** garder des captures d'écran.

## 10. Limites et suite
- **Afficher :** pas de vrai changement d'éclairage, une seule graine, accord écrit et enregistrement OSF à obtenir.
- **Dire :** « La prochaine étape est de tester sous de vraies lampes, avec un protocole enregistré à l'avance. »
