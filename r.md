# Mission : interface React pour LightShift-PatchCore

Tu es un développeur front-end senior. Construis dans ce dépôt une interface web **React**, en français, qui :

1. reprend l'identité visuelle du site existant `LightShift_demo_web/` ;
2. affiche de **vraies** décisions sur des photos de **bouteilles**, calculées par l'API Python du projet ;
3. présente les résultats de la bouteille, puis ceux de l'étude générale sur quatre autres objets (VisA).

**L'exemple principal est la bouteille (MVTec AD, `bottle`) : accueil, démonstration et mode Présenter.** L'équipe l'a choisie parce
qu'elle marche bien. C'est permis à une condition : le dire, et garder l'étude générale visible.

Elle servira à une soutenance devant un jury, sur un PC Windows sans carte graphique, parfois sans internet.

Lis ce fichier en entier avant de coder. Si un point contredit le dépôt, arrête-toi et signale-le.

---

## 1. Le projet

Un contrôle qualité automatique compare des photos de pièces à des photos de pièces normales. **Quand l'éclairage change, il
rejette de bonnes pièces.** LightShift corrige cela sans réentraîner le réseau.

| Terme | Sens |
|---|---|
| PatchCore | Méthode de base. Donne un score d'anomalie ; au-dessus du **seuil**, la pièce est déclarée défectueuse |
| B1 | Mémoire de pièces normales enrichie avec d'autres éclairages. **Absente de l'API** : résultats archivés seulement |
| B2 | Mesures réalignées vers l'éclairage d'origine. `b2a` utilise quelques images du nouvel éclairage, `b2b` aucune |
| B3 | Seuil recalculé avec des images normales du nouvel éclairage |
| α = 10 % | Part de fausses alarmes visée, **en moyenne** sur les tirages de calibration |
| Fausse alarme (FPR) | Pièce normale rejetée |
| Défaut trouvé (rappel) | Pièce défectueuse bien rejetée |

Équipe, à citer telle quelle : **Yassine, Abdelbari et Saad**.

---

## 2. Règles à ne jamais enfreindre

1. **Aucun chiffre inventé.** Un score, un seuil ou une décision vient de l'API. Un résultat d'étude vient de
   `results/demo_bouteille/` ou `results/visa_exploratoire/`. Sinon, affiche « non disponible ».
2. **Aucun calcul scientifique en JavaScript** : ni score, ni seuil, ni simulation du modèle.
3. **Ne modifie pas le code Python existant**, ni `configs/`, `results/`, `docs/PROTOCOL.md`, `app/streamlit_demo/`, ni l'environnement
   `.venv`. Seuls ajouts permis hors de `web/` : des lignes dans `.gitignore` et un court document `docs/REACT_DEMO.md`.
4. **Ne modifie et ne supprime rien dans `LightShift_demo_web/`.** C'est une source de style en lecture seule, hors de Git.
   Ne copie jamais son dossier `jury/`. Il contient des photos MVTec AD (licence CC BY-NC-SA 4.0) que l'équipe garde en local. Même règle
   pour les photos de bouteilles de la section 7 : jamais dans `web/`, ni dans Git, ni dans une capture publiée.
5. **N'ouvre pas les objets VisA `cashew`, `chewinggum`, `fryum` et `pipe_fryum`** : ils sont réservés à une validation future.
6. **Ne reprends aucun chiffre ni texte de résultat de l'ancien site.** Ils portent sur des vis de synthèse. N'ajoute pas non plus les vis
   réelles (`screw`) : c'est la catégorie la moins bien reproduite, et elle n'a pas été testée sous un autre éclairage.
7. **Aucune donnée ne quitte le PC** : pas de CDN, pas de police distante, pas de statistiques d'usage, pas d'appel externe.
8. **Aucun commit, aucun push, aucune mise en ligne** sans accord explicite de l'utilisateur.
9. **Ne présente jamais la bouteille comme le résultat général**, ni le projet comme terminé ou validé officiellement. Les mentions de la
   section 8 restent visibles.

---

## 3. Technique

| Élément | Choix |
|---|---|
| Emplacement | Nouveau dossier `web/` à la racine du dépôt |
| Base | Vite, React, TypeScript strict. Versions stables actuelles, `package-lock.json` conservé |
| Machine | Windows 11, Node 22.14, npm 11 |
| Navigation | `react-router-dom`, routes avec `#` |
| Style | CSS du projet avec variables et CSS Modules. Pas de Tailwind, pas de bibliothèque de composants |
| Graphiques | SVG écrit dans des composants React, comme sur l'ancien site |
| Polices | `@fontsource-variable/archivo` (importer la version avec l'axe de largeur) et `@fontsource/instrument-serif` (italique) |
| Tests | Vitest, React Testing Library, MSW pour imiter l'API **dans les tests seulement** |

Organisation attendue :

```text
web/
├── public/film/            108 images du film d'accueil
├── scripts/sync-results    lit les CSV et JSON du dépôt, écrit src/data/
├── src/api/                client typé, erreurs, types
├── src/components/         composants communs
├── src/pages/              une page par dossier
├── src/styles/             variables et styles globaux
├── src/data/               fichiers générés, jamais modifiés à la main
└── vite.config.ts
```

- **Accès à l'API.** Elle n'autorise pas les appels d'une autre origine (pas de CORS). Le front appelle donc `/api/...`, et Vite
  relaie vers `http://127.0.0.1:8000/...` en retirant `/api`. Configure ce relais pour `dev` **et** `preview`.
- **Serveur local seulement** : écoute sur `127.0.0.1`.
- **Résultats.** `sync-results` s'exécute avant `dev`, `build` et `test`. Il échoue clairement si un fichier ou une colonne manque.
- Ajoute `node_modules/` au `.gitignore`. `dist/` y est déjà.

---

## 4. Style à reproduire

Avant d'écrire du CSS, étudie `LightShift_demo_web/index.html` (tous les styles y sont), `home.js`, `cursor.js`, et la fin de
`diag.js` pour le mode présentation. Pour voir le site, lance `python lancer_demo.py` dans ce dossier. Des captures se trouvent dans
`LightShift_demo_web/jury/screenshots/` : regarde-les, ne les copie pas.

**Impression générale :** cinéma industriel. Fond presque noir, blanc cassé, un seul orange vif. Très grands titres serrés, mots en
italique à empattements, peu de cadres, beaucoup de vide. Le site doit sembler être le même, pas un tableau de bord générique.

### Couleurs

| Variable | Valeur | Usage |
|---|---|---|
| `--paper` | `#0b0b0c` | Fond |
| `--ink` | `#f3f1ec` | Texte, élément choisi, pièce acceptée |
| `--soft` | `#a5a29c` | Texte secondaire |
| `--line` | `#2c2b2d` | Filets |
| `--edge` | `#57555a` | Bord des boutons et champs |
| `--stage` | `#18181a` | Zone d'image, fond secondaire |
| `--bad` | `#ff5a26` | Anomalie, action principale, page active, contour de focus |
| `--on` | `#0b0b0c` | Texte sur blanc cassé ou orange |
| `--note` | `#ffbe3c` | Étiquette de statut des données |

Pas d'autre couleur d'accent, pas de dégradé violet ou bleu, pas de mode clair.

### Typographie

- Texte : **Archivo**, 16 px, interligne 1,5. Jamais moins de 13 px.
- Titres : Archivo 750 à 820, interlettrage négatif, interligne serré.
- Accent : **Instrument Serif italique**, pour quelques mots (`<em>`) ou en lettres évidées
  (`color: transparent; -webkit-text-stroke: 1.4px rgb(243 241 236 / .8)`).
- Titre d'accueil : « LightShift » en `clamp(64px, 17.2vw, 292px)`, avec « PatchCore » évidé en dessous, à droite.
- Chiffres en `font-variant-numeric: tabular-nums`. Format français : `10,6 %`, virgule et espace insécable.

### Formes et composants

- Largeur maximale 1400 px ; marges `max(16px, 2.4vw)`.
- Coins de 4 px ; pilules de rayon 99 px pour les choix et les appels à l'action. Pas d'ombres décoratives.
- Cibles cliquables d'au moins 44 px de haut.

| Composant | Modèle dans l'ancien site |
|---|---|
| En-tête collant, flou, avec pastille moitié blanche, moitié orange | `.top` |
| Bandeau de statut des données | `.src`, `.syn` |
| Choix segmenté, puces | `.seg`, `.chips` |
| Bouton principal et secondaire | `.btn`, `.bt2` |
| Bloc de décision sous la photo | `.ver` |
| Barre score / seuil | `.bar` |
| Grands chiffres | `.kp`, `.big` |
| Bande de vignettes | `.strip` |
| Liste des pages avec aperçu | `.rows`, `.pv` |
| Barre du mode présentation | `#pr` |

### Mouvement

- Courbe principale : `cubic-bezier(.2, .8, .2, 1)`. Entrée de page : 0,5 s, 22 px vers le haut.
- Textes d'accueil révélés mot par mot (`.rv`), film piloté par le défilement.
- Curseur personnalisé de `cursor.js`, souris seulement. Sur une photo, montre un cadre **sans valeur** : l'API ne renvoie pas les
  scores par zone.
- Avec `prefers-reduced-motion`, aucune animation et curseur normal.

---

## 5. Pages

Menu : Inspecter, Calibrer, Dérive, Résultats, Système, et le bouton « Présenter ».

### 5.1 Accueil `#/`

Reprends la structure de l'ancien accueil : titre géant, film 3D au défilement, grands chiffres, explication en étapes, liste des pages.

- Copie les 108 images `LightShift_demo_web/f/000.webp` à `107.webp` (1280 × 720, 3,9 Mo) dans `web/public/film/`. Charge d'abord
  une image sur huit, puis le reste, comme `home.js`.
- Garde la loupe qui change la lumière. Note en bas de page : « Le film et la loupe sont des illustrations, pas une sortie du modèle. »
- Textes des panneaux, avec des chiffres **calculés par `sync-results` à partir de `demo_bouteille/eclairages.csv`** (moyenne des
  15 éclairages modifiés) :

| Panneau | Texte |
|---|---|
| Ouverture | La lumière change, *la pièce non.* Le contrôle automatique rejette alors de bonnes pièces. On corrige cela *sans réentraîner* le réseau. |
| Problème | **88 %** des bonnes bouteilles sont rejetées quand l'éclairage change. |
| Correction | Trente photos normales suffisent ici à *recalculer le seuil* (B3). |
| Résultat | **8 %** de fausses alarmes après correction. |
| Prix, même importance visuelle | Les défauts trouvés passent de **100 %** à **93 %**. |
| Étude générale, lue dans `visa_exploratoire/decalages.csv` | Sur quatre autres objets, les fausses alarmes passent de **67 %** à **11 %**, et les défauts trouvés de **97 %** à **81 %**. |

- Explication en étapes : au défilement, les fausses alarmes et les défauts trouvés de la bouteille, pour PatchCore puis B3, aux niveaux 1, 2
  et 3.
- Bouton principal : « Inspecter une bouteille ».

### 5.2 Inspecter `#/inspecter`, la page la plus importante

1. L'utilisateur choisit le **nom de l'éclairage** : liste des éclairages déjà calibrés, ou nouveau nom.
2. Il dépose une ou plusieurs photos (glisser-déposer ou bouton), en PNG ou JPEG.
3. Il clique sur « Analyser ». Les photos partent **une par une**, avec l'avancement réel (« 3 sur 10 »).
4. Pour la photo choisie, montre côte à côte :
   - à gauche, « PatchCore, seuil d'origine » ;
   - à droite, la méthode calibrée, ou « Aucune calibration pour cet éclairage » avec un lien vers Calibrer.
5. Chaque côté affiche la carte de chaleur, la décision, la barre score / seuil, le score, le seuil et la p-valeur.
6. En dessous : la bande de vignettes et un tableau récapitulatif, exportable en CSV.

- **Décision :** « Anomalie » ou « Pièce acceptée », avec une icône. Jamais la couleur seule.
- **L'API ne connaît pas la vérité.** N'écris donc « fausse alarme », « défaut manqué » ou « bonne décision » que si
  l'utilisateur a indiqué « Je sais que cette pièce est : normale / défectueuse ». Ce choix est facultatif, reste dans le
  navigateur et n'influence aucun calcul.
- **Carte de chaleur :** l'API renvoie une image déjà dessinée sur le carré central vu par le modèle. Affiche-la telle quelle, avec :
  « Indicative. L'échelle de couleurs est commune aux deux méthodes, mais change d'une photo à l'autre. Un défaut hors du carré
  central n'est pas vu. »
- Avec le modèle factice, affiche un bandeau orange : « MODÈLE FACTICE : ces résultats ne viennent pas de PatchCore. »

### 5.3 Calibrer `#/calibrer`

- Champs : nom de l'éclairage, photos normales, méthode, opérateur, jeton.
- Méthodes proposées :

| Choix affiché | `b2_variant` | `n_correction` | Minimum d'images |
|---|---|---|---|
| **B3 seul** (choix initial) | `none` | 0 | 9 |
| B2b + B3 | `b2b` | 0 | 9 |
| B2a + B3 (utile sous une ombre forte) | `b2a` | choisi par l'utilisateur, 1 ou plus | `n_correction` + 9 |

- Pour B2a, propose 10 images de correction sur 30, avec la mention « réglage de démonstration ». N'affiche pas `b2c` : le vrai modèle
  le refuse.
- Case obligatoire : « J'ai vérifié ces photos : elles sont toutes normales. » Elle se décoche si la sélection change.
- Le jeton est saisi par l'utilisateur, dans un champ masqué. Il reste en mémoire : jamais dans le code, l'URL, le stockage du navigateur
  ou les journaux.
- L'API ne donne pas de progression : affiche le temps écoulé, jamais un pourcentage inventé. Mesure sur ce PC : 30 photos en 8 s environ.
- Après succès : seuil, rang `k`, nombre d'images, et cette phrase : « En moyenne sur les tirages, au plus 10 % de fausses alarmes. Pour
  ce tirage, le taux réel peut aller de {fpr_draw_p05} à {fpr_draw_p95}, si les futures images ressemblent à celles-ci. »
- Si `k` est égal à `n_calibration` : « Le seuil est le score le plus élevé : une seule photo atypique peut le fausser. Avec 19 images
  de calibration ou plus, ce n'est plus le cas. »
- Liste des calibrations : date, éclairage, méthode, seuil, opérateur, active ou non, et un bouton pour réactiver une ancienne version.

### 5.4 Dérive `#/derive`

- Choix de l'éclairage calibré, puis lecture de `/drift`.
- Graphique des scores récents avec la ligne du seuil, et répartition des scores de calibration.
- État de l'alerte : pas assez de données (moins de 20 photos), aucune alerte, ou alerte. En cas d'alerte : « Vérification humaine demandée.
  Une vraie série de défauts la déclenche aussi. Aucune recalibration automatique. »
- Dérive moyenne des mesures (`feature_drift.mean`), avec une explication en une phrase.
- Journal des dernières décisions (`/history`).

### 5.5 Résultats `#/resultats`

Lit seulement les données générées depuis `results/`. **Cette page doit marcher même si l'API est arrêtée.** Deux onglets :

**Onglet 1, « Bouteille »** (ouvert au départ), depuis `demo_bouteille/eclairages.csv` :

- trois grands chiffres, avec le choix de la méthode : fausses alarmes, défauts trouvés, nombre de photos (20 normales, 63 défectueuses) ;
- courbes par famille d'éclairage et par niveau ; tableau complet, **y compris les ombres fortes** ;
- mention : « Exemple choisi parce qu'il marche bien. Une graine, un tirage de calibration. »

**Onglet 2, « Étude sur quatre objets »**, depuis `visa_exploratoire/` :

- tableau des méthodes (`decalages.csv`), avec l'AUROC ;
- courbes par famille et par niveau (`par_famille.csv`) ;
- tableau par objet (`par_objet.csv`) ;
- cas limites, flou et perspective (`autres_conditions.csv`).

Dans les deux onglets, **montre toujours les fausses alarmes et les défauts trouvés ensemble.** Ne fais jamais la moyenne des deux études.

### 5.6 Système `#/systeme`

- Schéma simple : photo → carré central → WideResNet-50 → comparaison à la mémoire → score → seuil → décision.
- État en direct : `/health` et `/metrics` (modèle, mémoire, seuil d'origine, calibrations actives, temps de réponse).
- Encadré « Limites », avec les points de la section 8.

### 5.7 Mode « Présenter »

Barre en bas de l'écran, comme l'ancien site : titre, phrase, numéro d'étape, chronomètre, flèches du clavier, Échap pour quitter.

| Étape | Page | Message |
|---|---|---|
| 1 | Accueil | La lumière change, la bouteille non. |
| 2 | Inspecter | PatchCore, avec son seuil d'origine, rejette toutes les bonnes bouteilles. |
| 3 | Calibrer | Trente photos normales du nouvel éclairage refont le seuil. |
| 4 | Inspecter | Mêmes photos, deux décisions. |
| 5 | Résultats, onglet Bouteille | Beaucoup moins de fausses alarmes, et la plupart des défauts restent trouvés. |
| 6 | Résultats, onglet Étude | Sur d'autres objets, le gain est réel, mais plus de défauts sont manqués. |
| 7 | Système | Ce que le projet ne montre pas encore. |

Le mode ne lance aucun calcul tout seul.

---

## 6. Contrat de l'API

Formats relevés sur la vraie API le 1er janvier 2027. Code : `src/lightshift/service/api.py`. Si un format diffère, le code fait foi.

### Lancer le vrai modèle (PowerShell, à la racine du dépôt)

```powershell
$env:PYTHONPATH = "src"
$env:LIGHTSHIFT_MODEL = "patchcore"
$env:LIGHTSHIFT_BANK_ARTIFACT = "outputs\artifacts\bottle.npz"
$env:LIGHTSHIFT_API_TOKEN = "<choisi par l'utilisateur>"
.venv\Scripts\python -m uvicorn app.api_v2:app --host 127.0.0.1 --port 8000
```

Sans `LIGHTSHIFT_MODEL`, l'API sert un **modèle factice**, utile pour développer vite. Avec `bottle.npz`, le vrai modèle ne connaît qu'un
produit : `mvtec-bottle`. Lis ce nom dans `/health`, ne l'écris pas en dur. Une photo d'un autre objet donne un résultat sans valeur :
l'interface doit le dire.

### Routes

| Route | Rôle |
|---|---|
| `GET /health` | État, modèle, calibrations actives. 503 si le modèle est indisponible |
| `POST /predict` | Analyse une photo |
| `POST /calibrate` | Crée une calibration. En-tête `X-API-Token` |
| `GET /calibrations` | Liste, la plus récente d'abord |
| `POST /calibrations/{id}/activate` | Réactive une version. Corps `{"operator": "..."}`, même en-tête |
| `GET /drift?product=&lighting=` | Dérive. 404 sans calibration |
| `GET /history?limit=` | Dernières décisions, de 1 à 1000 |
| `GET /metrics` | Nombre d'appels et temps de réponse |
| `GET /demo/sample`, `GET /demo/calibration-set` | Images de synthèse, modèle factice seulement (404 sinon) |

### `GET /health`

```json
{"status": "degraded",
 "model": {"name": "patchcore-wrn50", "product": "mvtec-bottle", "bank_rows": 1176, "alpha": 0.1, "source_threshold": 2.6327,
           "source_calibration_images": 20, "mock": false, "version": "...", "bank_version": "...",
           "labels": {"baseline": "...", "adapted": "...", "notice": "..."}},
 "bank_loaded": true, "store": {"writable": true}, "active_calibrations": {}, "warnings": ["no active calibration: ..."]}
```

`degraded` est normal tant qu'aucune calibration n'est active : ce n'est pas une panne. Une clé de `active_calibrations` a la forme
`produit/éclairage`.

### `POST /predict`

Demande : `{"image": "<base64>", "product": "mvtec-bottle", "lighting": "shade-3"}`

Réponse pour une bouteille **normale** sous une ombre forte : PatchCore la rejette, la méthode calibrée l'accepte.

```json
{"prediction_id": "...", "product": "mvtec-bottle", "lighting": "shade-3",
 "baseline": {"method": "PatchCore (source threshold)", "score": 7.0893, "threshold": 2.6327, "p_value": 0.0476,
              "decision": "defect", "calibration_id": null, "heatmap": "data:image/png;base64,..."},
 "adapted": {"method": "LightShift (b2a + B3)", "score": 5.6230, "threshold": 5.8882, "p_value": 0.5238, "decision": "normal",
             "calibration_id": "...", "b2_variant": "b2a", "alpha": 0.1, "heatmap": "data:image/png;base64,..."},
 "adapted_unavailable_reason": null, "latency_ms": 305.3, "mock_model": false, "model_notice": "..."}
```

- Sans calibration active, `adapted` vaut `null` et `adapted_unavailable_reason` est rempli.
- `decision` vaut `defect` ou `normal`. Il y a anomalie si `score > threshold`, strictement.
- Avec `b2_variant: "none"`, affiche « B3 seul », pas « LightShift (none + B3) ».

### `POST /calibrate`

Demande :

```json
{"product": "mvtec-bottle", "lighting": "temperature-2", "images": ["<base64>", "..."], "b2_variant": "none", "n_correction": 0,
 "confirmed_normal": true, "operator": "Yassine", "activate": true}
```

Réponse 201 : `calibration_id`, `created_at`, `lighting`, `n_total`, `n_correction`, `n_calibration`, `b2_variant`, `k`, `threshold`,
`expected_fpr`, `fpr_draw_p05`, `fpr_draw_p95`, `operator`, `active`, entre autres.

### `GET /drift`

Champs utiles : `calibration_scores`, `recent_scores`, `threshold`, `source_threshold`, `feature_drift.mean`, et `score_drift` avec `status`
(`insufficient data`, `ok` ou `alarm`), `recent`, `min_recent` et parfois `p_value`.

### Pièges

- **Chaque appel à `/predict` est enregistré et compte dans la dérive.** Ne l'appelle que sur un clic. Aucun appel au montage d'un composant
  (React l'exécute deux fois en mode strict), aucune relance automatique d'un `POST`, aucun double envoi.
- **Limites :** 8 000 000 de caractères par image en base64, 12 millions de pixels, 200 images par calibration. Vérifie avant l'envoi.
- **Orientation :** l'API ignore l'orientation EXIF des photos de téléphone. Si elle n'est pas normale, redresse la photo dans le navigateur et
  envoie-la en PNG. Sinon, envoie le fichier d'origine, sans le recompresser.
- **Nom d'éclairage :** `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`. Donc ni espace ni accent : explique-le sous le champ.
- **`detail` prend trois formes :** un texte, un objet avec `message`, ou une liste d'erreurs de validation. Cette liste peut contenir toute
  l'image envoyée : ne l'affiche jamais en brut.

### Messages d'erreur en français

| Cas | Message |
|---|---|
| API injoignable | L'API ne répond pas. Lancez-la, puis réessayez. + commande à copier |
| 403 | Jeton absent ou incorrect, ou calibration désactivée sur le serveur. |
| 404 produit | Ce modèle ne connaît pas ce produit. |
| 409 à la calibration | Certaines photos ont déjà servi à construire le modèle. Choisissez-en d'autres. |
| 413 | Photo trop lourde, ou trop de photos. |
| 422 photo | Fichier illisible. Utilisez une photo PNG ou JPEG. |
| 422 trop peu d'images | Il faut au moins {minimum_images} photos ; vous en avez choisi {n}. |
| 503 | Le modèle n'est pas disponible sur le serveur. |

Pour tout autre cas : message français général, et texte d'origine dans un détail repliable.

---

## 7. Modèle et photos de la démonstration

**Tout est déjà prêt sur ce PC.** Si un élément manque, relance cette commande (2 à 3 minutes) :

```powershell
.venv\Scripts\python scripts\prepare_bottle_demo.py --photos D:\LightShift-demo\photos_react\bottle
```

| Élément | Emplacement |
|---|---|
| Modèle de l'API | `outputs/artifacts/bottle.npz` (ignoré par Git) |
| Photos | `D:\LightShift-demo\photos_react\bottle\<éclairage>\` |
| → `calibration_normales` | 30 photos normales, pour la page Calibrer |
| → `test_normales`, `test_defauts` | 10 photos normales et 10 défectueuses, pour la page Inspecter |

Éclairages : `reference`, puis `brightness`, `gamma`, `contrast`, `temperature` et `shade`, chacun de `-1` à `-3`. Utilise ces noms comme nom
d'éclairage dans l'interface. Aucune photo de calibration ou de test n'a servi à construire le modèle.

- N'utilise pas `D:\LightShift-demo\photos_reelles` : ce dossier est prévu pour Streamlit, et certaines de ses photos sont dans la mémoire de
  l'API.
- L'interface précise : « Éclairage simulé par ordinateur ».
- **Ne retire aucune photo parce que son résultat est mauvais.**

### Scénario conseillé, mesuré avec la vraie API

| Ordre | Éclairage | Méthode | Bonnes bouteilles rejetées | Défauts trouvés |
|---|---|---|---:|---:|
| 1 | `temperature-2` (lampe plus chaude) | PatchCore | 10 sur 10 | 10 sur 10 |
| | | **B3 seul** | **0 sur 10** | **10 sur 10** |
| 2 | `brightness-3` (lumière très faible) | PatchCore | 10 sur 10 | 10 sur 10 |
| | | **B3 seul** | **0 sur 10** | **10 sur 10** |
| 3 | `shade-3` (ombre forte) | PatchCore | 10 sur 10 | 10 sur 10 |
| | | B3 seul | 1 sur 10 | 6 sur 10 |
| | | **B2a + B3**, 10 images de correction | **0 sur 10** | **10 sur 10** |

Le troisième cas montre à quoi sert B2. Ces nombres servent à vérifier ton travail : l'interface affiche ce que l'API répond, jamais ce tableau.

---

## 8. Chiffres et limites à afficher

Valeurs de contrôle : elles doivent sortir des CSV, pas être recopiées dans le code.

**Bouteille**, `results/demo_bouteille/eclairages.csv`. Moyenne des 15 éclairages modifiés, 20 photos normales et 63 défectueuses. Le CSV donne
des nombres de photos : pourcentage = `fausses_alarmes / normales` ou `defauts_trouves / defauts`.

| Méthode dans le CSV | Fausses alarmes | Défauts trouvés |
|---|---:|---:|
| `PatchCore` | 88,3 % | 100,0 % |
| `B3` | 8,3 % | 93,2 % |
| `B2b+B3` | 10,3 % | 95,3 % |
| `B2a+B3` | 8,7 % | 97,2 % |

**Étude générale**, `results/visa_exploratoire/decalages.csv`. Moyenne de quatre objets (`candle`, `macaroni1`, `pcb1`, `pcb4`) et de 15 éclairages.

| Méthode dans le CSV | Fausses alarmes | Défauts trouvés | AUROC |
|---|---:|---:|---:|
| `PatchCore` | 66,8 % | 96,9 % | 0,931 |
| `B3` | 10,6 % | 80,8 % | 0,931 |
| `B1+B3` | 9,7 % | 82,0 % | 0,944 |
| `B2a bornée ×2 + B3` | 9,8 % | 80,0 % | 0,953 |
| `B2b+B3` | 8,8 % | 78,3 % | 0,944 |
| `B2a+B3` | 9,9 % | 72,7 % | 0,929 |

`B2a bornée` n'existe pas dans l'API : n'associe jamais ses chiffres à la méthode `b2a` de la page Inspecter.

**Mentions permanentes**, dans le bandeau sous l'en-tête :

| Où | Texte |
|---|---|
| Accueil, Inspecter, Calibrer, Dérive, onglet Bouteille | Démonstration · bouteilles réelles MVTec AD, éclairages simulés · exemple choisi parce qu'il marche bien |
| Onglet Étude | Étude exploratoire · photos réelles VisA, éclairages simulés · pas une validation officielle |

**Limites à écrire sur la page Système :**

- aucun test sous un vrai changement de lampe ;
- une seule graine, et cinq objets au total ;
- la bouteille est un cas favorable : sur les quatre autres objets, B3 trouve 81 % des défauts en moyenne ;
- B3 réduit les fausses alarmes, mais fait manquer plus de défauts ;
- dans l'étude générale, aucune variante de B1 ou de B2 ne trouve nettement plus de défauts que B3 seul, en moyenne ;
- flou, perspective et ombre forte restent difficiles ;
- de très petits défauts peuvent être manqués.

---

## 9. Qualité

- **Français simple et correct** partout, avec accents. Aucun texte anglais venu de l'API, sauf dans un détail repliable.
- **États prévus sur chaque page :** vide, chargement, succès, erreur, API arrêtée, modèle factice.
- **Accessibilité :** tout se fait au clavier, focus visible, contraste d'au moins 4,5:1, étiquettes de champs, résultats annoncés
  (`role="status"`), tableau de valeurs pour chaque graphique.
- **Écrans :** 1920, 1366, 768 et 390 px de large, sans défilement horizontal de la page.
- **Sans internet :** tout fonctionne, polices comprises.
- **Sobriété :** chaque bibliothèque ajoutée doit être justifiée. Pas de fonction non demandée.

---

## 10. Étapes de travail

À la fin de chaque étape, montre ce qui marche, avec des captures d'écran réelles, et signale ce qui ne marche pas.

1. **Lecture.** Note l'état de `git status`. Résume en dix lignes le style, l'API et les règles. Signale toute contradiction.
2. **Base.** Projet Vite, styles, polices, en-tête, composants communs, client API et erreurs.
   **Arrête-toi et demande l'avis de l'utilisateur sur le style.**
3. **Inspecter et Calibrer**, avec le modèle factice puis le vrai.
4. **Résultats, Dérive et Système.**
5. **Accueil et mode Présenter.**
6. **Vérification finale** et `docs/REACT_DEMO.md` : installation, lancement, photos, limites.

### Liste de contrôle finale

- [ ] `npm run build`, `npm test` et la vérification TypeScript passent.
- [ ] Parcours complet dans un navigateur avec le **vrai** modèle, sur les trois cas de la section 7. Les nombres sont identiques au tableau.
- [ ] Les décisions affichées sont identiques aux réponses brutes de l'API.
- [ ] Les chiffres des deux onglets de Résultats correspondent aux tableaux de la section 8.
- [ ] Un clic sur « Analyser » crée exactement une ligne par photo dans `/history`.
- [ ] Testés : API arrêtée, mauvais jeton, trop peu de photos, fichier illisible, modèle factice.
- [ ] La page Résultats marche avec l'API arrêtée.
- [ ] Aucun appel réseau hors de `127.0.0.1` ou `localhost`.
- [ ] Aucune photo de jeu de données, aucun jeton et aucun chemin personnel dans `web/`.
- [ ] `git status` ne montre de nouveau que `web/`, `docs/REACT_DEMO.md` et `.gitignore`. Note son état **avant** de commencer : d'autres
      fichiers y sont déjà.
- [ ] Les tests Python existants passent toujours : `.venv\Scripts\python -m unittest discover -s tests -t .`

Dans ton message final, sépare clairement : fait et vérifié, fait mais non vérifié, non fait. Puis demande à l'utilisateur s'il veut un commit.
