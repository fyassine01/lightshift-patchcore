"""Results tab of the Streamlit demo: the archived exploratory study on real VisA images.

Reads results/visa_exploratoire/ (written by experiments/visa_exploratory_report.py). It computes no score and no
threshold, and never mixes these figures with the images the user uploads in the other tab.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "visa_exploratoire"
FAMILIES = {"brightness": "Luminosité", "gamma": "Gamma", "contrast": "Contraste", "temperature": "Température", "shade": "Ombre"}
METHODS = ("PatchCore", "B3", "B1+B3", "B2a+B3", "B2a bornée ×2 + B3", "B2b+B3", "B2c+B3", "B1+B2b+B3")
COLOURS = ("#257de0", "#f47230", "#00b894")         # at most three curves: these three stay distinct for everyone
DEFAULT = ("PatchCore", "B3", "B2a bornée ×2 + B3")
STATUS = ("Étude exploratoire du 1er janvier 2027 : 4 objets VisA réels (candle, macaroni1, pcb1, pcb4), éclairages simulés, "
          "une graine. Ce n'est pas la validation officielle du protocole.")
CONCLUSIONS = (
    "**Le problème vient surtout du seuil.** Quand l'éclairage change, PatchCore rejette en moyenne 67 % des pièces normales.",
    "**B3 apporte l'essentiel du gain**, mais il fait aussi manquer plus de défauts : 97 % trouvés avant, 81 % après.",
    "**En moyenne, aucune variante de B1 ou de B2 ne trouve nettement plus de défauts que B3 seul.** B1 et B2a bornée aident "
    "surtout quand le changement est fort ; ce point a été remarqué après coup et reste à confirmer.",
)


def read(name: str) -> list[dict]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def _number(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def load() -> dict:
    return {"shifts": read("decalages.csv"), "other": read("autres_conditions.csv"), "objects": read("par_objet.csv"),
            "families": read("par_famille.csv"),
            "questions": json.loads((RESULTS / "questions.json").read_text(encoding="utf-8"))}


def table(rows, key: str = "methode", methods=METHODS) -> list[dict]:
    """Rows shown to the reader, in percent: recall always next to the false alarms."""
    keep = [r for r in rows if r["methode"] in methods]
    return [{key: r[key], **({"methode": r["methode"]} if key != "methode" else {}), "fausses_alarmes": 100 * r["fpr"],
             "defauts_trouves": 100 * r["recall"], "auroc": r["auroc"]} for r in keep]


def curves(rows, family: str, methods) -> list[dict]:
    """Long rows (method, level, measure, value in percent) for one family."""
    return [{"methode": r["methode"], "niveau": int(r["niveau"]), "mesure": name, "valeur": 100 * r[key]}
            for r in rows if r["famille"] == family and r["methode"] in methods
            for key, name in (("fpr", "Fausses alarmes"), ("recall", "Défauts trouvés"))]


def show() -> None:
    import altair as alt
    import streamlit as st

    st.header("Résultats sur de vraies images")
    st.info(STATUS)
    try:
        data = load()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Résultats absents ou illisibles ({error}). Relancez experiments/visa_exploratory_report.py.")
        return
    columns = {"methode": "Méthode", "objet": "Objet", "conditions": "Condition",
               "fausses_alarmes": st.column_config.NumberColumn("Fausses alarmes", format="%.1f %%"),
               "defauts_trouves": st.column_config.NumberColumn("Défauts trouvés", format="%.1f %%"),
               "auroc": st.column_config.NumberColumn("AUROC", format="%.3f")}
    by_method = {r["methode"]: r for r in data["shifts"]}
    st.subheader("En moyenne sur 15 éclairages modifiés")
    for column, name in zip(st.columns(3), DEFAULT):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            left, right = st.columns(2)
            left.metric("Fausses alarmes", f"{100 * by_method[name]['fpr']:.0f} %")
            right.metric("Défauts trouvés", f"{100 * by_method[name]['recall']:.0f} %")
    for line in CONCLUSIONS:
        st.markdown("- " + line)
    st.dataframe(table(data["shifts"]), hide_index=True, width="stretch", column_config=columns)
    st.caption("Cible de fausses alarmes : 10 %. Toutes les méthodes avec B3 utilisent 20 images normales du nouvel éclairage. "
               "B2a bornée limite l'amplification de B2 à × 2 : c'est un correctif, hors protocole gelé.")

    st.subheader("Selon le type et la force du changement")
    left, right = st.columns([1, 2])
    family = left.selectbox("Éclairage modifié", list(FAMILIES), format_func=FAMILIES.get, key="res_family")
    chosen = right.multiselect("Méthodes (3 au maximum)", METHODS, default=DEFAULT, max_selections=3, key="res_methods")
    if chosen:
        chart = alt.Chart(alt.Data(values=curves(data["families"], family, chosen))).mark_line(
            point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
            x=alt.X("niveau:O", title="Niveau", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("valeur:Q", title="%", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("methode:N", title=None, legend=alt.Legend(orient="top", labelLimit=260),
                            scale=alt.Scale(domain=chosen, range=list(COLOURS[:len(chosen)]))),
            tooltip=[alt.Tooltip("methode:N", title="Méthode"), alt.Tooltip("niveau:O", title="Niveau"),
                     alt.Tooltip("valeur:Q", title="%", format=".1f")]).properties(width=430, height=260)
        st.altair_chart(chart.facet(column=alt.Column("mesure:N", title=None, sort=["Fausses alarmes", "Défauts trouvés"])))
    else:
        st.caption("Choisissez au moins une méthode.")

    st.subheader("Détail")
    left, right = st.columns(2)
    with left:
        st.markdown("**Par objet**")
        names = sorted({r["objet"] for r in data["objects"]})
        piece = st.selectbox("Objet", names, key="res_object")
        st.dataframe(table([r for r in data["objects"] if r["objet"] == piece]), hide_index=True, width="stretch",
                     column_config=columns)
    with right:
        st.markdown("**Cas limites et éclairage de référence**")
        names = {"reference": "Éclairage de référence", "flou": "Flou", "perspective": "Perspective"}
        case = st.selectbox("Condition", list(names), format_func=names.get, key="res_case")
        st.dataframe(table([r for r in data["other"] if r["conditions"] == case]), hide_index=True, width="stretch",
                     column_config=columns)
    st.markdown("**Localisation du défaut (AU-PRO à 0,30 ; le maximum est 1)**")
    names = {"PatchCore": "PatchCore", "B1": "B1", "b2a": "B2a", "b2a_cap2": "B2a bornée", "B2b": "B2b", "B1+B2b": "B1+B2b"}
    st.dataframe([{"methode": names[k], "reference": v["reference"], "fort": v["level 3"]}
                  for k, v in data["questions"]["au_pro_030"].items()], hide_index=True, width="stretch", column_config={
                      "methode": "Méthode", "reference": st.column_config.NumberColumn("Éclairage de référence", format="%.3f"),
                      "fort": st.column_config.NumberColumn("Éclairage très modifié (niveau 3)", format="%.3f")})

    st.subheader("Ce que ces résultats ne montrent pas")
    st.markdown("- Aucun **vrai** changement d'éclairage : les conditions sont calculées à partir des mêmes photos.\n"
                "- Quatre objets et une seule graine ; le nombre d'images cibles (QR4) et la taille de la banque n'ont pas été "
                "étudiés sur ces images.\n"
                "- L'accord écrit de l'encadrant et l'enregistrement OSF manquent encore.")
    st.caption("Rapport complet : docs/RAPPORT_VISA_EXPLORATOIRE.md. Images : VisA, CC BY 4.0.")
