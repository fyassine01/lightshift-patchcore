"""Streamlit interface of the exploratory demo (docs/STREAMLIT_DEMO.md). Steps 1 to 4: PatchCore + B3, logic in
core.py. Step 5: PatchCore against LightShift (B2 + B3) under a lighting change, logic in lighting.py.
Second tab: archived results on real images, in results.py.

    streamlit run app/streamlit_demo/main.py
"""
import hashlib
import sys
import time
from html import escape
from pathlib import Path

import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from app.streamlit_demo import core, lighting, results as archive  # noqa: E402
from lightshift import conformal  # noqa: E402
from lightshift.patchcore import PatchCoreConfig, weights_path  # noqa: E402
from lightshift.splits import LeakageError  # noqa: E402

st.set_page_config(page_title="LightShift-PatchCore", page_icon="🔍", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 2.5rem}
[data-testid="stMetricValue"] {font-size: 1.6rem}
.pill {display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 700; color: #fff}
.pill.ok {background: #006c10} .pill.ko {background: #b3261e}
.facts {width: 100%; margin-top: .8rem} .facts td {padding: .25rem 0; border: 0} .facts td + td {text-align: right; font-weight: 600}
.scale {height: 12px; border-radius: 4px; background: linear-gradient(90deg, #8a8a8a, #a38076 50%, #c2745c 75%, #ed6338)}
.ticks {display: flex; justify-content: space-between; font-size: .85rem; color: #555}
</style>""", unsafe_allow_html=True)

S = st.session_state
for key, default in (("model", None), ("load_seconds", None), ("bank", None), ("calibration", None),
                     ("calibration_seconds", None), ("comparison", None), ("results", {}), ("views", {}), ("files", {})):
    S.setdefault(key, default)


def fr(value: float, digits: int = 3) -> str:
    return f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def reset(*keys):
    for key in keys:
        S[key] = {} if key in ("results", "views") else None


def upload(role: str, label: str) -> list[core.Item]:
    """Uploader with read errors, repeated images and thumbnails. Returns the usable, distinct images."""
    files = st.file_uploader(label, type=["png", "jpg", "jpeg"], accept_multiple_files=True, key=f"up_{role}")
    cache = S.files.setdefault(role, {})
    current = {f.file_id: f for f in files}
    for old in set(cache) - set(current):
        del cache[old]
    for file_id, f in current.items():
        if file_id not in cache:
            try:
                cache[file_id] = core.make_item(f.name, f.getvalue())
            except core.ImageError as error:
                cache[file_id] = str(error)
    for entry in (cache[i] for i in current):
        if isinstance(entry, str):
            st.error(entry)
    items, repeated = core.unique(cache[i] for i in current if isinstance(cache[i], core.Item))
    if repeated:
        st.warning("Images en double ignorées : " + ", ".join(i.name for i in repeated))
    if items:
        st.write(f"**{len(items)}** image(s) utilisable(s)")
        with st.container(height=190):
            st.image([i.thumbnail for i in items], caption=[i.name for i in items], width=110)
    return items


def signature(items) -> str:
    return hashlib.sha256("".join(sorted(i.image_id for i in items)).encode()).hexdigest()[:16]


def confirm_normal(role: str, items) -> bool:
    """The confirmation is tied to the selection: another selection asks again."""
    return st.checkbox("J'ai vérifié ces images : elles sont toutes normales (sans défaut).",
                       key=f"ok_{role}_{signature(items)}", disabled=not items)


try:
    ALPHA = core.protocol_alpha()
    PROTOCOL = core.protocol_version()
except (OSError, ValueError, KeyError) as error:
    st.error(f"Protocole gelé illisible ou modifié : {error}")
    st.stop()
MINIMUM = conformal.min_calibration_size(ALPHA)
CONFIG = PatchCoreConfig()

st.title("LightShift-PatchCore — Détection intelligente des anomalies industrielles")
st.markdown("*Détection d'anomalies visuelles à l'aide de PatchCore et analyse des résultats.*")
st.warning(core.NOTICE, icon="⚠️")

demo_tab, results_tab = st.tabs(["Démonstration sur vos images", "Résultats sur de vraies images"])


def demonstration():
    # ------------------------------------------------------------------ 1
    st.header("1. Configuration du modèle")
    with st.container(border=True):
        cells = [("Backbone", "WideResNet-50"), ("Couches", " + ".join(CONFIG.layers)),
                 ("Résolution", f"{CONFIG.resize} → {CONFIG.imagesize} px"),
                 ("Coreset", f"{CONFIG.coreset_percentage * 100:g} %"), ("Voisins (k)", str(CONFIG.num_nn)),
                 ("Seed", str(CONFIG.seed)), ("Alpha", fr(ALPHA, 2)), ("Protocole", f"v{PROTOCOL}")]
        for start in (0, 4):
            for column, (name, value) in zip(st.columns(4), cells[start:start + 4]):
                column.metric(name, value)
        if st.button("Charger le modèle", disabled=S.model is not None or S.bank is not None):
            try:
                with st.spinner("Vérification des poids et chargement…"), core.LOCK:
                    t0 = time.perf_counter()
                    S.model = core.new_model(CONFIG)
                    S.load_seconds = time.perf_counter() - t0
                st.rerun()
            except (OSError, ValueError) as error:
                st.error(f"Modèle non chargé : {error}")
        loaded = S.model is not None or S.bank is not None
        if loaded:
            st.success(f"Modèle chargé en {fr(S.load_seconds, 1)} s. Poids ImageNet ({CONFIG.weights}) : SHA-256 vérifié.")
        else:
            st.info("Modèle non chargé. Poids préentraînés : "
                    + ("fichier présent, vérifié au chargement." if weights_path().exists() else "fichier absent."))

    # ------------------------------------------------------------------ 2
    st.header("2. Images normales et mémoire PatchCore")
    with st.container(border=True):
        bank_items = upload("bank", f"Images normales de référence (PNG ou JPEG, {core.MAX_BANK_IMAGES} au maximum)")
        bank_ok = confirm_normal("bank", bank_items)
        if len(bank_items) > core.MAX_BANK_IMAGES:
            st.error(f"Trop d'images : {core.MAX_BANK_IMAGES} au maximum pour limiter la mémoire vive.")
        ready = loaded and bank_ok and 0 < len(bank_items) <= core.MAX_BANK_IMAGES
        if st.button("Construire la mémoire PatchCore", type="primary", disabled=not ready):
            reset("model", "bank", "calibration", "comparison", "results", "views")      # free the old model before loading another
            bar = st.progress(0.0, "Extraction des caractéristiques…")
            try:
                S.bank = core.build_bank(bank_items, lambda n, total: bar.progress(
                    n / total, f"Caractéristiques : {n}/{total} images" if n < total else "Sélection du coreset…"))
            except (ValueError, RuntimeError, MemoryError, OSError) as error:
                st.error(f"Mémoire non construite : {error or type(error).__name__}. Recharger le modèle pour réessayer.")
            else:
                st.rerun()
        if not loaded:
            st.caption("Chargez d'abord le modèle (étape 1).")
        if S.bank:
            report = S.bank.report
            st.success("Mémoire construite.")
            for column, (name, value) in zip(st.columns(4), [
                    ("Images utilisées", str(report.images)), ("Patches extraits", fr(report.patches, 0)),
                    ("Patches mémorisés", fr(report.bank_size, 0)), ("Temps", f"{fr(S.bank.seconds, 1)} s")]):
                column.metric(name, value)
            if bank_items and {i.image_id for i in bank_items} != set(S.bank.image_ids):
                st.warning("La sélection a changé depuis la construction. Reconstruisez la mémoire pour l'utiliser.")

    # ------------------------------------------------------------------ 3
    st.header("3. Calibration du seuil (B3)")
    with st.container(border=True):
        st.caption(f"Images normales, différentes de la mémoire et prises sous le même éclairage que les images à tester. "
                   f"Minimum : {MINIMUM} pour alpha = {fr(ALPHA, 2)}. À l'étape 5, ce seuil devient le « seuil source ».")
        cal_items = upload("cal", "Images normales de calibration")
        cal_ok = confirm_normal("cal", cal_items)
        overlap = core.shared(cal_items, S.bank.image_ids) if S.bank else []
        if overlap:
            st.error("Images déjà utilisées dans la mémoire, à retirer : " + ", ".join(i.name for i in overlap))
        if cal_items and len(cal_items) < MINIMUM:
            st.error(f"Données insuffisantes : {len(cal_items)} image(s), il en faut au moins {MINIMUM}. Aucun seuil n'est calculé.")
        ready = S.bank is not None and cal_ok and not overlap and len(cal_items) >= MINIMUM
        if st.button("Calibrer le seuil", type="primary", disabled=not ready):
            reset("calibration", "comparison", "results", "views")
            bar = st.progress(0.0, "Calcul des scores…")
            try:
                S.calibration, S.calibration_seconds = core.calibrate(
                    S.bank, cal_items, ALPHA, lambda n, total: bar.progress(n / total, f"Scores : {n}/{total} images"))
            except (LeakageError, conformal.InsufficientCalibrationError, core.ImageError, RuntimeError) as error:
                st.error(f"Seuil non calculé : {error}")
            else:
                st.rerun()
        if S.bank is None:
            st.caption("Construisez d'abord la mémoire (étape 2).")
        if S.calibration:
            cal = S.calibration
            st.success(f"Seuil calculé en {fr(S.calibration_seconds, 1)} s.")
            for column, (name, value) in zip(st.columns(4), [
                    ("Seuil", fr(cal.threshold)), ("Alpha", fr(cal.alpha, 2)), ("Images de calibration", str(cal.n)),
                    ("Rang k", f"{cal.k} sur {cal.n}")]):
                column.metric(name, value)
            st.caption(f"En moyenne sur les tirages de calibration, B3 garantit au plus {fr(100 * cal.alpha, 0)} % de fausses alarmes, "
                       f"si les images sont échangeables. Pour un seul tirage de {cal.n} images, le taux réel peut aller de "
                       f"{fr(100 * cal.fpr_p05, 1)} % à {fr(100 * cal.fpr_p95, 1)} % (5e au 95e percentile).")
            if cal.k == cal.n:
                st.info("Ici, le seuil est le score le plus élevé des images de calibration : une seule photo atypique suffit à "
                        "le fausser. Avec 19 images ou plus, ce n'est plus le cas.")
            if cal_items and {i.image_id for i in cal_items} != set(cal.image_ids):
                st.warning("La sélection a changé depuis la calibration. Recalibrez pour l'utiliser.")

    # ------------------------------------------------------------------ 4
    st.header("4. Tester de nouvelles images")
    with st.container(border=True):
        test_items = upload("test", "Images à analyser, normales ou défectueuses")
        used = set(S.bank.image_ids if S.bank else ()) | set(S.calibration.image_ids if S.calibration else ())
        refused = core.shared(test_items, used)
        if refused:
            st.error("Images exclues du test, car déjà utilisées dans la mémoire ou la calibration : "
                     + ", ".join(i.name for i in refused))
        candidates = [i for i in test_items if i.image_id not in used]
        if st.button("Analyser les images", type="primary", disabled=not (S.calibration and candidates)):
            reset("results", "views")
            bar = st.progress(0.0, "Analyse…")
            for n, item in enumerate(candidates, 1):
                try:
                    result = core.analyse(S.bank, S.calibration, item)
                except (ValueError, RuntimeError) as error:
                    st.error(f"{item.name} : analyse impossible ({error})")
                    continue
                S.results[item.image_id] = result
                S.views[item.image_id] = core.overlay(core.model_view(item.image(), CONFIG), result.heatmap, result.threshold)
                bar.progress(n / len(candidates), f"{n}/{len(candidates)} images")
            bar.empty()
        if not S.calibration:
            st.caption("Calibrez d'abord le seuil (étape 3).")

    results = [S.results[i.image_id] for i in candidates if i.image_id in S.results]
    if results:
        if len(results) < len(candidates):
            st.info(f"{len(candidates) - len(results)} image(s) pas encore analysée(s).")
        st.subheader("Résultats")
        stats = core.summary(results)
        for column, (name, value) in zip(st.columns(4), [
                ("Images analysées", str(stats["images"])), ("Anomalies détectées", str(stats["anomalies"])),
                ("Classées normales", str(stats["normales"])), ("Temps moyen", f"{fr(stats['temps_moyen_s'], 2)} s")]):
            column.metric(name, value)
        st.markdown('<span class="pill ok">✓ NORMAL</span> score ≤ seuil &nbsp;&nbsp; '
                    '<span class="pill ko">✕ ANOMALIE</span> score &gt; seuil', unsafe_allow_html=True)
        st.markdown('<div class="scale"></div><div class="ticks"><span>0</span><span>seuil</span><span>2 × seuil et plus</span></div>',
                    unsafe_allow_html=True)
        st.caption("Échelle des heatmaps, identique pour toutes les images. La carte est lissée : son maximum peut être plus "
                   "bas que le score. Elle est indicative ; le seuil B3 porte sur l'image entière.")
        for r in results:
            with st.container(border=True):
                original, heat, facts = st.columns([1, 1, 1])
                original.image(r.item.image(), caption="Image originale", width="stretch")
                heat.image(S.views[r.image_id], caption="Heatmap PatchCore (zone analysée)", width="stretch")
                kind, text = ("ko", "✕ ANOMALIE") if r.decision == core.ANOMALY else ("ok", "✓ NORMAL")
                share = 100 * core.visible_share(r.item.size, CONFIG)
                facts.markdown(
                    f'<b>{escape(r.name)}</b><br><br><span class="pill {kind}">{text}</span><table class="facts">'
                    f"<tr><td>Score d'anomalie</td><td>{fr(r.score)}</td></tr><tr><td>Seuil</td><td>{fr(r.threshold)}</td></tr>"
                    f"<tr><td>Temps d'inférence</td><td>{fr(r.seconds, 2)} s</td></tr>"
                    f"<tr><td>Zone analysée</td><td>{fr(share, 0)} % de la photo</td></tr></table>", unsafe_allow_html=True)
        st.caption("Le modèle n'analyse que le carré central : un défaut au bord de la photo n'est pas vu.")
        st.subheader("Tableau récapitulatif")
        st.dataframe(core.rows(results), hide_index=True, width="stretch", column_config={
            "image": "Image", "prediction": "Prédiction",
            "score": st.column_config.NumberColumn("Score", format="%.3f"),
            "seuil": st.column_config.NumberColumn("Seuil", format="%.3f"),
            "temps_s": st.column_config.NumberColumn("Temps (s)", format="%.2f")})
        left, right = st.columns(2)
        left.download_button("Exporter en CSV", core.to_csv(results), "lightshift_resultats.csv", "text/csv", width="stretch")
        right.download_button("Exporter en JSON", core.to_json(results, S.bank, S.calibration), "lightshift_resultats.json",
                              "application/json", width="stretch")
        st.caption("Aucune métrique scientifique (AUROC, F1, précision, rappel) n'est calculée dans cette démonstration.")

    # ------------------------------------------------------------------ 5
    st.header("5. Changement d'éclairage : PatchCore ou LightShift ?")
    with st.container(border=True):
        st.caption("Importez vos photos prises sous l'éclairage de référence. L'application simule ensuite le nouvel éclairage "
                   "sur les images normales cibles et sur les images de l'étape 4. LightShift = B2 (alignement des statistiques) "
                   "+ B3 (seuil recalculé).")
        target_items = upload("target", f"Images normales cibles, nouvelles ({MINIMUM + 1} au minimum, 30 conseillées)")
        target_ok = confirm_normal("target", target_items)
        clash = core.shared(target_items, used | {i.image_id for i in test_items})
        if clash:
            st.error("Images déjà utilisées dans une autre étape, à retirer : " + ", ".join(i.name for i in clash))
        enough = len(target_items) > MINIMUM
        if target_items and not enough:
            st.error(f"Données insuffisantes : {len(target_items)} image(s), il en faut au moins {MINIMUM + 1} "
                     f"(1 pour B2 et {MINIMUM} pour B3).")
        left, right = st.columns(2)
        family = left.selectbox("Type de changement d'éclairage", list(lighting.FAMILIES), format_func=lighting.FAMILIES.get)
        n_correction = right.number_input(
            "Images réservées à B2 (les autres servent à B3)", min_value=1, step=1, disabled=not enough,
            max_value=max(1, len(target_items) - MINIMUM), key=f"k_{len(target_items)}",
            value=lighting.default_correction(len(target_items), ALPHA) if enough else 1)
        bounded = st.checkbox(f"Limiter l'amplification de B2 à × {lighting.MAX_RESCALE:g} (correctif, hors protocole gelé)", value=True,
                              help="Sans limite, B2 peut multiplier par 100 un canal presque constant et fausser le seuil, "
                                   "surtout sur des motifs répétitifs comme une grille. Décochez pour utiliser B2a telle que "
                                   "le protocole la décrit.")
        if enough and n_correction < lighting.ADVISED_CORRECTION:
            st.warning(f"B2 n'a que {int(n_correction)} image(s)\u00a0: ses statistiques sont instables et LightShift peut manquer des défauts. "
                       f"Donnez-lui au moins {lighting.ADVISED_CORRECTION} images, donc {lighting.ADVISED_CORRECTION + MINIMUM} images cibles "
                       "au total. Sinon, fiez-vous plutôt à «\u00a0B3 seul\u00a0».")
        st.caption(lighting.SETTINGS_NOTE)
        ready = S.calibration is not None and candidates and target_ok and enough and not clash
        if st.button("Comparer les méthodes", type="primary", disabled=not ready):
            reset("comparison")
            bar = st.progress(0.0, "Calcul des quatre niveaux…")
            try:
                S.comparison = lighting.compare(
                    S.bank, S.calibration, target_items, candidates, family=family, n_correction=int(n_correction), alpha=ALPHA,
                    bounded=bounded, progress=lambda n, total: bar.progress(n / total, f"{n}/{total} images analysées"))
            except (ValueError, RuntimeError) as error:
                st.error(f"Comparaison impossible : {error}")
            bar.empty()
        if not (S.calibration and candidates):
            st.caption("Calibrez d'abord le seuil (étape 3) et importez des images à tester (étape 4).")

    if S.comparison:
        comparison = S.comparison
        if (comparison.family, comparison.n_correction, comparison.bounded, set(comparison.correction_ids + comparison.calibration_ids),
                set(comparison.test_ids)) != (family, n_correction, bounded, {i.image_id for i in target_items},
                                              {i.image_id for i in candidates}):
            st.warning("Les réglages ou les images ont changé depuis ce calcul. Relancez la comparaison pour les appliquer.")
        st.subheader(f"Comparaison côte à côte : {lighting.FAMILIES[comparison.family].lower()}")
        chosen = st.select_slider("Sévérité du changement", lighting.LEVELS,
                                  value=2, format_func=lambda v: "0 (référence)" if v == 0 else str(v))
        result = comparison.levels[chosen]
        for column, method in zip(st.columns(3), lighting.METHODS):
            alarms = sum(t.decisions[method] == core.ANOMALY for t in result.tests)
            column.metric(f"{method} : anomalies", f"{alarms} sur {len(result.tests)}")
            column.caption(f"Seuil : {fr(result.thresholds[method])}")
        st.caption(f"PatchCore garde le seuil source. B3 seul et LightShift utilisent les mêmes {comparison.n_target} images "
                   f"normales cibles ; LightShift en réserve {comparison.n_correction} à B2. L'application ne connaît pas les "
                   "vraies étiquettes : à vous de juger quelles alarmes sont justifiées. Chaque heatmap va de 0 à 2 × le seuil "
                   "de sa méthode.")
        facts = lighting.threshold_facts(comparison, chosen)
        if facts["seuil_anormalement_haut"]:
            st.warning(f"Seuil LightShift anormalement haut\u00a0: {fr(facts['seuil'])}, pour un score médian de "
                       f"{fr(facts['score_median'])}. Des défauts peuvent passer inaperçus. L'image {facts['image']} fixe ce seuil\u00a0: "
                       "vérifiez qu'elle est normale et bien cadrée, et donnez plus d'images à B2. Ne la retirez pas "
                       "seulement parce que son score est élevé : la garantie de B3 ne tiendrait plus.")
        elif facts["seuil_est_le_maximum"]:
            st.info(f"Le seuil LightShift est le score le plus élevé de ses {facts['images']} images B3 (image {facts['image']}) : "
                    "une seule photo atypique peut le fausser. Avec 30 images cibles, dont 20 pour B3, ce n'est plus le cas.")
        for t in result.tests:
            with st.container(border=True):
                st.markdown(f"<b>{escape(t.item.name)}</b>", unsafe_allow_html=True)
                shifted = lighting.view(t.item, comparison.family, chosen, CONFIG)
                columns = st.columns(3)
                columns[0].image(shifted, caption="Image sous le nouvel éclairage (zone analysée)", width="stretch")
                for column, method in zip(columns[1:], (lighting.VANILLA, lighting.LIGHTSHIFT)):
                    limit = result.thresholds[method]
                    column.image(core.overlay(shifted, t.maps[method], limit), caption=method, width="stretch")
                    kind, text = ("ko", "✕ ANOMALIE") if t.decisions[method] == core.ANOMALY else ("ok", "✓ NORMAL")
                    column.markdown(f'<span class="pill {kind}">{text}</span> score {fr(t.scores[method])} / seuil {fr(limit)}',
                                    unsafe_allow_html=True)
        st.dataframe(lighting.rows(comparison, chosen), hide_index=True, width="stretch",
                     column_order=["image", "methode", "score", "seuil", "prediction", "temps_s"], column_config={
                         "image": "Image", "methode": "Méthode", "prediction": "Prédiction",
                         "score": st.column_config.NumberColumn("Score", format="%.3f"),
                         "seuil": st.column_config.NumberColumn("Seuil", format="%.3f"),
                         "temps_s": st.column_config.NumberColumn("Temps (s)", format="%.3f")})

        st.subheader("Dérive des scores et des caractéristiques")
        drift = lighting.drift_rows(comparison)
        left, right = st.columns(2)
        with left:
            st.markdown("**Scores PatchCore d'images toutes normales**")
            order = ["Calibration"] + [f"Niveau {lvl}" for lvl in lighting.LEVELS]
            points = alt.Chart(alt.Data(values=lighting.normal_rows(comparison))).mark_circle(
                size=70, opacity=0.55, color="#257de0").encode(
                x=alt.X("condition:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("score:Q", title="Score d'anomalie", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("condition:N", title="Condition"), alt.Tooltip("score:Q", title="Score", format=".3f")])
            limit = alt.Data(values=[{"y": comparison.source_threshold, "t": "seuil source"}])
            line = alt.Chart(limit).mark_rule(color="#191919", strokeDash=[5, 4]).encode(y="y:Q")
            label = alt.Chart(limit).mark_text(align="left", dx=4, dy=-8, color="#191919").encode(
                x=alt.value(0), y="y:Q", text="t:N")
            st.altair_chart((points + line + label).properties(height=300), width="stretch")
            st.caption("Au-dessus de la ligne, PatchCore donnerait une fausse alarme avec le seuil source.")
        with right:
            st.markdown("**Dérive des statistiques de canal, avant et après B2**")
            lines = [{"niveau": d["niveau"], "derive": d[key], "serie": name} for d in drift
                     for key, name in (("derive_avant_b2", "Avant B2"), ("derive_apres_b2", "Après B2"))]
            chart = alt.Chart(alt.Data(values=lines)).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
                x=alt.X("niveau:O", title="Sévérité", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("derive:Q", title="Écart moyen, en écarts-types source"),
                color=alt.Color("serie:N", title=None, sort=["Avant B2", "Après B2"], legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["Avant B2", "Après B2"], range=["#f47230", "#257de0"])),
                tooltip=[alt.Tooltip("serie:N", title="Série"), alt.Tooltip("niveau:O", title="Sévérité"),
                         alt.Tooltip("derive:Q", title="Dérive", format=".3f")])
            st.altair_chart(chart.properties(height=300), width="stretch")
            st.caption("Mesurée sur les images de B3, que B2 n'a pas vues.")
        alarms = [str(d["niveau"]) for d in drift if d["alerte"] == "alarm"]
        if alarms:
            st.warning("Alerte de dérive (test de Mann-Whitney) aux niveaux " + ", ".join(alarms)
                       + " : une vérification humaine est demandée. L'application ne recalibre jamais seule.")
        elif any(d["alerte"] == "insufficient data" for d in drift):
            st.info("Alerte de dérive non calculée : il faut au moins 20 images normales cibles.")
        else:
            st.success("Aucune alerte de dérive.")
        st.dataframe(drift, hide_index=True, width="stretch", column_order=[
            "niveau", "derive_avant_b2", "derive_apres_b2", "score_median_normales", "normales_au_dessus_du_seuil_source",
            "normales", "facteur_b2_max", "canaux_au_dessus_de_la_borne"], column_config={
                "niveau": "Sévérité", "normales": "Images normales",
                "facteur_b2_max": st.column_config.NumberColumn("Facteur B2 max.", format="%.1f"),
                "canaux_au_dessus_de_la_borne": f"Canaux > × {lighting.MAX_RESCALE:g}",
                "derive_avant_b2": st.column_config.NumberColumn("Dérive avant B2", format="%.3f"),
                "derive_apres_b2": st.column_config.NumberColumn("Dérive après B2", format="%.3f"),
                "score_median_normales": st.column_config.NumberColumn("Score médian (normales)", format="%.3f"),
                "normales_au_dessus_du_seuil_source": "Au-dessus du seuil"})
        left, right = st.columns(2)
        left.download_button("Exporter la comparaison en CSV", lighting.to_csv(comparison), "lightshift_comparaison.csv",
                             "text/csv", width="stretch")
        right.download_button("Exporter la comparaison en JSON", lighting.to_json(comparison, S.bank),
                              "lightshift_comparaison.json", "application/json", width="stretch")


with demo_tab:
    demonstration()
with results_tab:
    archive.show()
