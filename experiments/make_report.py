"""Render the eight-page research report into docs/Rapport_LightShift_PatchCore.pdf."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from lightshift.calibration import read
from lightshift.paths import (
    REPORT_PDF,
    RESULTS_COMPACT_DIR,
    RESULTS_GRID_DIR,
    RESULTS_MULTI_DIR,
    RESULTS_PIXEL_DIR,
)

TEAL = "#12685d"
INK = "#173331"
GRAY = "#526364"
GOLD = "#b46a29"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})


def fr(x, d=3):
    return f"{float(x):.{d}f}".replace(".", ",")


def page(pdf, num, title, sub):
    f = plt.figure(figsize=(8.27, 11.69), facecolor="#fffefb")
    f.text(0.085, 0.954, "LIGHTSHIFT  /  PATCHCORE", weight="bold", color=TEAL, fontsize=10)
    f.text(0.915, 0.954, "ÉTUDE EXPÉRIMENTALE  ·  11 DÉC. 2026", ha="right", color=GRAY, fontsize=9)
    f.add_artist(plt.Line2D([0.085, 0.915], [0.937, 0.937], transform=f.transFigure, color=TEAL, lw=1))
    f.text(0.085, 0.895, title, fontsize=22, color=INK, weight="bold")
    f.text(0.085, 0.858, sub, fontsize=11, color=GRAY)
    f.text(0.085, 0.045, "ENSA Berrechid  ·  Ingénierie des Systèmes d’Information et Big Data", fontsize=8, color=GRAY)
    f.text(0.915, 0.045, f"{num} / 8", fontsize=9, ha="right", color=TEAL)
    return f


def paragraph(f, y, body):
    f.text(0.085, y, textwrap.fill(body, 89), va="top", fontsize=10.8, linespacing=1.48, color=INK)


def heading(f, y, title):
    f.text(0.085, y, title, fontsize=14, weight="bold", color=TEAL)


def table(f, box, headers, records, widths=None):
    ax = f.add_axes(box)
    ax.axis("off")
    t = ax.table(cellText=records, colLabels=headers, colWidths=widths, cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (i, j), c in t.get_celld().items():
        c.set_linewidth(0.4)
        c.set_edgecolor("#dde5df")
        c.set_facecolor(TEAL if i == 0 else ("#edf3ef" if i % 2 else "#fffefb"))
        c.set_text_props(color="white" if i == 0 else INK, weight="bold" if i == 0 else "normal")


def close(pdf, f):
    pdf.savefig(f)
    plt.close(f)


def pick(records, **fields):
    return next(r for r in records if all(str(r[k]) == str(v) for k, v in fields.items()))


def report(destination=REPORT_PDF):
    destination.parent.mkdir(parents=True, exist_ok=True)
    multi = read(RESULTS_MULTI_DIR / "multicategory_summary.csv")
    compact = read(RESULTS_COMPACT_DIR / "metrics.csv")
    with PdfPages(
        destination,
        metadata={"Title": "LightShift-PatchCore", "Author": "Abdelbari BENOUARRAK, Yassine FARAH, Saad BENHAIMER"},
    ) as pdf:
        f = page(pdf, 1, "Détecter un défaut sous une autre lumière", "Abdelbari BENOUARRAK  ·  Yassine FARAH  ·  Saad BENHAIMER")
        heading(f, 0.79, "Résumé")
        paragraph(
            f,
            0.755,
            "Une caméra plus sombre peut faire augmenter la distance entre un objet sain et les exemples mémorisés par PatchCore. Nous avons étudié séparément le classement des images et la décision au seuil d’alarme. Sur 261 images MVTec AD, trois catégories et trois graines, la réponse dépend fortement de la catégorie. L’étude comporte aussi un diagnostic de localisation et un banc d’ablation compact sur les bouteilles.",
        )
        heading(f, 0.58, "Résultat principal à 60 % de luminosité")
        data = [r for r in multi if r["seed"] == "42" and float(r["factor"]) == 0.6]
        table(
            f,
            [0.085, 0.39, 0.83, 0.15],
            ["Catégorie", "Fausses alertes¹", "Défauts manqués¹", "F1 combiné"],
            [
                [r["category"], r["baseline_fp"] + " → " + r["combined_fp"], r["baseline_fn"] + " → " + r["combined_fn"], fr(r["combined_f1"])]
                for r in data
            ],
        )
        paragraph(
            f,
            0.36,
            "¹ Référence → B2+B3, graine 42. Sur les bouteilles, 19 des 20 fausses alertes disparaissent au prix de trois défauts manqués. Sur les grilles, le seuil cible accepte presque tous les objets. Les résultats justifient un diagnostic par catégorie avant de choisir une règle d’inspection.",
        )
        heading(f, 0.19, "Objet de la livraison")
        paragraph(
            f,
            0.16,
            "Le dépôt contient les scores, les protocoles exécutables, une API de prédiction et de calibration, une interface de comparaison et les résultats agrégés. Les chiffres portent sur des transformations synthétiques de MVTec AD.",
        )
        close(pdf, f)

        f = page(pdf, 2, "Protocole et travaux associés", "Images normales pour l’apprentissage et la calibration · test officiel réservé")
        heading(f, 0.79, "De l’image au score")
        paragraph(
            f,
            0.75,
            "PatchCore [1] conserve des vecteurs de régions saines. Notre pilote extrait les couches 2 et 3 d’un Wide ResNet-50-2 préentraîné sur ImageNet et gelé. Chaque photo redimensionnée à 224 × 224 produit 784 vecteurs de 1 536 dimensions. Un coreset de 697 patchs représente les 69 776 candidats. Le score image est la plus grande distance d’un patch à son voisin sain le plus proche.",
        )
        table(
            f,
            [0.085, 0.46, 0.83, 0.14],
            ["Groupe par catégorie", "Utilisation"],
            [
                ["89 normales sources", "Construction de la banque"],
                ["20 normales sources", "Seuil initial"],
                ["20 normales cibles B2", "Moments par canal sous la lumière cible"],
                ["20 autres normales B3", "Seuil conforme des scores cibles"],
            ],
            [0.35, 0.65],
        )
        heading(f, 0.40, "Positionnement")
        paragraph(
            f,
            0.365,
            "PaDiM [2] modélise une distribution gaussienne par position spatiale. Nous l’utilisons comme comparaison de nature différente dans le banc compact. L’alignement par canal traite la dérive des deux premiers moments marginaux. CORAL [3] tient compte aussi des covariances. Liao et al. [4] apprennent une adaptation par transport optimal ; nous évaluons une reproduction locale réduite de ce mécanisme.",
        )
        paragraph(
            f,
            0.18,
            "Données [5]. Les 83 bouteilles, 78 grilles et 100 transistors sont les mêmes originales à chaque luminosité. Chaque catégorie a sa banque distincte. Les groupes sont construits avant toute transformation. Les résultats à seuil oracle servent uniquement à diagnostiquer l’écart de calibration.",
        )
        close(pdf, f)

        f = page(pdf, 3, "Classement et décisions", "Quatre méthodes · quatre luminosités · trois découpages reproductibles")
        paragraph(
            f,
            0.80,
            "B2 aligne les descripteurs sur les moments sources. B3 choisit un seuil sur les scores des normales cibles. À 5 % de fausses alertes visées et pour 20 images, ce seuil est le maximum des scores de calibration. B2+B3 applique les deux opérations dans cet ordre.",
        )
        ax = f.add_axes([0.13, 0.445, 0.74, 0.24])
        for cat, col in zip(("bottle", "grid", "transistor"), (TEAL, GOLD, "#5468a5")):
            a = np.array(
                [
                    [float(pick(multi, category=cat, seed=seed, factor=factor)["delta_f1"]) for factor in (1.0, 0.8, 0.6, 0.4)]
                    for seed in (17, 42, 73)
                ]
            )
            ax.plot([1, 0.8, 0.6, 0.4], a.mean(0), marker="o", color=col, label=cat)
            ax.fill_between([1, 0.8, 0.6, 0.4], a.min(0), a.max(0), color=col, alpha=0.13)
        ax.axhline(0, color=GRAY, lw=0.7)
        ax.invert_xaxis()
        ax.set_xlabel("Facteur de luminosité")
        ax.set_ylabel("F1 combiné − F1 référence")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        paragraph(
            f,
            0.365,
            "La ligne donne la moyenne par catégorie sur les graines 17, 42 et 73. La bande donne les extrêmes des trois expériences. Une différence négative indique que la méthode combinée fait moins bien au F1. Les mêmes images sont réutilisées entre graines ; la bande décrit la sensibilité au découpage.",
        )
        heading(f, 0.21, "Incertitude et tests appariés")
        paragraph(
            f,
            0.18,
            "Pour chaque condition, 4 000 tirages bootstrap stratifiés partagent les indices entre méthodes. Les intervalles portent sur le F1 à seuil fixé. Le test exact de McNemar compare les changements de décision correcte image par image. Les p-valeurs corrigées de Holm sur les 36 conditions figurent dans results/stats/paired_tests.csv.",
        )
        close(pdf, f)

        f = page(pdf, 4, "Pourquoi la grille échoue", "Séparer le choix des normales B2 du choix des normales B3")
        paragraph(
            f,
            0.80,
            "Avec la graine 42 et une luminosité de 60 %, la référence détecte 42 défauts sur 57. B2+B3 en détecte six. Le rang conforme est ici le dernier rang. Une normale dont le score est élevé peut donc déplacer le seuil de tout le lot.",
        )
        heading(f, 0.67, "Changer seulement B3")
        paragraph(
            f,
            0.635,
            "La banque, le lot B2 et les scores de test ont été fixés. Parmi les 50 normales réservées, tous les lots de 20 sont équiprobables. Le rang k est maximal dans C(k−1,19) lots. Ce décompte exact donne un F1 moyen de 0,366 pour B2+B3. Dans 99,85 % des lots, le F1 reste inférieur à celui de la référence (0,816).",
        )
        heading(f, 0.49, "Changer seulement les images servant à B2")
        b2 = read(RESULTS_GRID_DIR / "grid_b2_sensitivity.csv")
        table(
            f,
            [0.085, 0.265, 0.83, 0.18],
            ["Tirage B2", "Seuil B3", "AUROC", "Détectés / 57", "F1"],
            [[r["seed_b2"], fr(r["threshold"]), fr(r["auroc"]), r["detected"], fr(r["f1"])] for r in b2],
        )
        paragraph(
            f,
            0.23,
            "Dans ce second diagnostic, le lot B3 reste identique, mais ses scores et son seuil sont recalculés après chaque alignement. Le nombre de détections varie de 0 à 36. Le tirage 211 mérite une inspection des canaux de faible variance. Ces résultats dépendent de cette réserve et de ces 78 images de test.",
        )
        close(pdf, f)

        f = page(pdf, 5, "Où le modèle voit-il le défaut ?", "Localisation par pixel et par région sur les masques officiels")
        paragraph(
            f,
            0.80,
            "Nous redimensionnons les cartes de distances par interpolation bilinéaire à 224 × 224, et les masques par plus proche voisin. L’AUROC pixel compare pixels sains et anormaux. L’AU-PRO pondère également chaque région défectueuse connexe (8 voisins) et intègre le recouvrement jusqu’à 30 % de faux positifs, puis divise par 0,30.",
        )
        pix = []
        for cat in ("bottle", "grid", "transistor"):
            subset = read(RESULTS_PIXEL_DIR / f"pixel_{cat}.csv")
            a = pick(subset, factor=0.6, method="baseline")
            b = pick(subset, factor=0.6, method="B2")
            pix.append([cat, fr(a["pixel_auroc"]), fr(b["pixel_auroc"]), fr(a["aupro_30"]), fr(b["aupro_30"])])
        table(f, [0.085, 0.49, 0.83, 0.14], ["À 60 %", "AUROC réf.", "AUROC B2", "AU-PRO réf.", "AU-PRO B2"], pix)
        with np.load(RESULTS_PIXEL_DIR / "localization_example.npz") as ex:
            vmax = max(ex["raw"].max(), ex["aligned"].max())
            for i, (key, title) in enumerate((("raw", "Référence"), ("aligned", "B2"), ("mask", "Masque annoté"))):
                ax = f.add_axes([0.10 + i * 0.285, 0.286, 0.23, 0.154])
                ax.imshow(
                    ex[key],
                    cmap="gray" if key == "mask" else "inferno",
                    vmin=0,
                    vmax=1 if key == "mask" else vmax,
                )
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        paragraph(
            f,
            0.254,
            "Figure. Bouteille broken_large/000, luminosité 0,6. Les deux cartes partagent la même échelle. Masque adapté de MVTec AD [5], CC BY-NC-SA 4.0. B3 change seulement le seuil image.",
        )
        v = pick(read(RESULTS_PIXEL_DIR / "pixel_bottle.csv"), factor=0.6, method="B2")
        paragraph(
            f,
            0.155,
            f"La banque occupe {int(v['bank_bytes'])/2**20:.2f} Mio en float32. Sur CPU, pour bottle à 60 %, l’extraction et les deux cartes prennent {float(v['paired_inference_median_ms']):.0f} ms en médiane et {float(v['paired_inference_p95_ms']):.0f} ms au p95. Ces temps excluent lecture et rendu et ont été relevés pendant des calculs concurrents.",
        )
        close(pdf, f)

        f = page(pdf, 6, "Stress photométrique et ablations", "Protocole compact complémentaire sur les bouteilles")
        paragraph(
            f,
            0.80,
            "Pour comparer plusieurs banques sur CPU, une grille de 8 × 8 et 96 canaux fixes remplace la grille de 28 × 28. Le réseau gelé et les originales restent les mêmes. Les 5 696 candidats donnent 56, 569 ou 1 424 représentants. B1 conserve le même nombre de candidats et de représentants que sa référence.",
        )
        names = ("reference", "B1", "B2", "B3", "B2+B3", "B1+B2+B3", "instance", "CORAL+B3", "PaDiM-32")
        rec = [pick(compact, condition="brightness_2", method=m) for m in names]
        ot = read(RESULTS_COMPACT_DIR / "robust_sinkhorn.csv")[0]
        table(
            f,
            [0.085, 0.36, 0.83, 0.30],
            ["À 60 % · méthode", "AUROC", "F1", "Fausses alertes", "Défauts manqués"],
            [[r["method"] + (" (diag.)" if r["method"].startswith("B1") else ""), fr(r["auroc"]), fr(r["f1"]), r["fp"], r["fn"]] for r in rec + [ot]],
            [0.35, 0.15, 0.13, 0.2, 0.17],
        )
        heading(f, 0.305, "Ce qui varie dans le banc compact")
        paragraph(
            f,
            0.27,
            "Les essais couvrent cinq familles (luminosité, gamma, contraste, température de couleur et ombrage), trois sévérités, un flou et une déformation perspective. Les ablations à 60 % comparent les couches, les budgets mémoire, cinq familles de B1 et les tailles cibles 0, 1, 5, 20, 50. Pour 1 ou 5 normales, le seuil conforme à 5 % est infini. Avec 0 normale, le système revient au seuil source.",
        )
        paragraph(
            f,
            0.15,
            "Les chiffres de ce banc et du pilote intégral ont des échelles différentes. Les écarts entre méthodes se lisent à l’intérieur de chaque protocole. B1 (diag.) : banque contenant la famille testée, affirmation retirée.",
        )
        close(pdf, f)

        f = page(pdf, 7, "Dérive, déploiement et reproduction", "Du diagnostic scientifique à l’outil d’inspection")
        heading(f, 0.79, "Les statistiques de canal expliquent-elles la baisse ?")
        paragraph(
            f,
            0.755,
            "Pour chaque couche du modèle compact, nous mesurons la somme des écarts RMS des moyennes et des écarts-types entre source et cible. Sur les 15 conditions photométriques, la corrélation de rang de Spearman relie cette dérive à la perte d’AUROC image ou d’AU-PRO face à l’éclairage initial. Ces conditions partagent des images et n’établissent pas une relation causale.",
        )
        table(
            f,
            [0.085, 0.49, 0.83, 0.14],
            ["Couche", "Mesure de performance", "Spearman"],
            [[r["layer"], r["outcome"], fr(r["spearman"])] for r in read(RESULTS_COMPACT_DIR / "drift_correlations.csv")],
        )
        heading(f, 0.425, "Inspection et calibration")
        paragraph(
            f,
            0.39,
            "Le service FastAPI expose /predict, /calibrate, /health et /metrics. L’application affiche côte à côte les décisions et cartes de la référence et de B2+B3, puis conserve l’évolution des scores de la photo pour les luminosités choisies. Un profil personnalisé nécessite deux lots distincts de 20 bouteilles saines. Les profils personnalisés durent une session du serveur.",
        )
        paragraph(
            f,
            0.23,
            "Les CSV, les scripts, les tests, la recette Docker, la configuration de CI et le suivi MLflow accompagnent le projet. Le guide de reproduction donne les commandes. Les tests locaux incluent une vraie prédiction confrontée aux scores archivés et une calibration suivie d’une nouvelle prédiction.",
        )
        close(pdf, f)

        f = page(pdf, 8, "Conclusion et références", "Portée des conclusions et validations externes")
        paragraph(
            f,
            0.80,
            "Le principal enseignement est la séparation entre trois propriétés : classement des images, qualité de localisation et décision au seuil. À 60 % de luminosité, la bouteille illustre l’intérêt du recalibrage ; la grille illustre son coût possible. Le choix de l’échantillon B2 peut modifier le classement et le seuil recalibré, même quand les images B3 sont fixes.",
        )
        heading(f, 0.645, "Limites de généralisation")
        paragraph(
            f,
            0.61,
            "Les trois catégories et les trois graines documentent un protocole sur MVTec AD. La reproduction à un point de la référence publiée sur les trois catégories n’est pas acquise, notamment pour grid. Les ablations détaillées portent sur bottle en mode compact. Le flou et la perspective sont des stress synthétiques. Aucune conclusion sur les anomalies logiques ou sur les éclairages réels d’AD 2 ne découle de ces essais. B4 est optionnel et reste hors du périmètre livré.",
        )
        heading(f, 0.425, "Sources")
        refs = [
            (
                "[1] Roth et al. (2022). Towards Total Recall in Industrial Anomaly Detection. CVPR.",
                "https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html",
            ),
            (
                "[2] Defard et al. (2020). PaDiM: a Patch Distribution Modeling Framework.",
                "https://arxiv.org/abs/2011.08785",
            ),
            (
                "[3] Sun et Saenko (2016). Deep CORAL: Correlation Alignment for Deep Domain Adaptation.",
                "https://arxiv.org/abs/1607.01719",
            ),
            (
                "[4] Liao et al. (2025). Robust Distribution Alignment for Industrial Anomaly Detection.",
                "https://arxiv.org/abs/2503.14910",
            ),
            (
                "[5] MVTec Software. MVTec AD – benchmark et masques de vérité terrain.",
                "https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
            ),
            (
                "[6] MVTec Software. MVTec AD 2 – données publiques et évaluation privée officielle.",
                "https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2",
            ),
        ]
        for i, (title, url) in enumerate(refs):
            f.text(0.085, 0.385 - i * 0.049, textwrap.fill(title, 92), fontsize=9.3, color=TEAL, url=url, va="top")
        close(pdf, f)


if __name__ == "__main__":
    report()
