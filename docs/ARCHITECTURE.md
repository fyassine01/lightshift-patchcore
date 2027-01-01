# Architecture

## De la photo à la décision

![Construire, recalibrer, inspecter](architecture/architecture.svg)

1. **Construire**, une seule fois. Des photos normales passent dans WideResNet-50. On garde les statistiques d'origine et 1 %
   des zones, choisies pour représenter toutes les autres : c'est la mémoire. D'autres photos normales donnent le seuil d'origine.
2. **Recalibrer**, à chaque nouvel éclairage. Des photos normales prises sous cet éclairage servent à corriger les mesures (B2)
   et à calculer un nouveau seuil (B3). Une photo sert à l'un **ou** à l'autre, jamais aux deux.
3. **Inspecter**. La photo reçoit un score : la distance entre sa zone la plus inhabituelle et la mémoire. Au-dessus du seuil,
   la pièce est déclarée anormale.

Le réseau n'est jamais réentraîné. Aucune photo défectueuse n'entre dans la mémoire ni dans le calcul du seuil.

## Les couches du logiciel

```mermaid
flowchart TB
    subgraph I["Interfaces"]
        ST["Streamlit<br/>app/streamlit_demo/"]
        WEB["Page web<br/>app/static/v2/"]
        REACT["Interface React<br/>prévue, pas construite"]
    end
    API["API v2<br/>app/api_v2.py, service/"]
    EXP["Expériences<br/>experiments/"]
    M["Briques B1, B2, B3<br/>methods/, conformal.py"]
    PC["PatchCore<br/>patchcore.py"]
    RES["Tableaux et graphiques<br/>results/"]
    WEB --> API
    REACT -.-> API
    API --> M
    ST --> M
    EXP --> M
    M --> PC
    EXP --> RES
    RES --> ST
```

Streamlit appelle directement le code Python. La page web passe par l'API ; l'interface React fera de même. Les deux chemins
utilisent le même PatchCore et le même calcul du seuil.

| Module de `src/lightshift/` | Rôle |
|---|---|
| `patchcore.py` | Mesures WideResNet-50, mémoire, score et carte de chaleur |
| `methods/invariant_bank.py` | B1 |
| `methods/alignment.py` | B2 : B2a, B2b et B2c |
| `methods/threshold.py`, `conformal.py` | B3 |
| `methods/pipeline.py` | Assemble les briques en un détecteur |
| `shifts.py` | Éclairages simulés |
| `splits.py` | Groupes de photos séparés |
| `service/` | API, calibrations enregistrées, surveillance |

## Ce que chaque interface propose

| | Streamlit | API v2 |
|---|---|---|
| PatchCore et B3 | Oui | Oui |
| B2a et B2b | Oui | Oui |
| B2a bornée | Oui | Non |
| B1 | Non | Non |
| Construire une mémoire à partir de ses photos | Oui | Non, fichier préparé à l'avance |
| Modèle | Vrai WideResNet-50 | Factice par défaut, vrai modèle avec `LIGHTSHIFT_MODEL=patchcore` |

B1 est mesurée dans les expériences seulement. B2c existe dans le code, mais l'API la refuse avec le vrai modèle : son réglage
n'est pas encore fixé.

## Où sont les fichiers

| Élément | Emplacement | Dans Git |
|---|---|---|
| Mémoire, statistiques et seuil d'origine | `outputs/artifacts/*.npz` | Non |
| Calibrations de l'API | `outputs/service_store/` | Non |
| Photos et jeux de données | Hors du dépôt | Non |
| Tableaux et graphiques | `results/` | Oui |
| Protocole gelé | `configs/protocol_v2.2.toml` | Oui |

Pour aller plus loin : [rôle de chaque dossier](ORGANISATION_DU_DEPOT.md) · [guide technique et API](ENGINEERING_GUIDE.md) ·
[consignes pour l'interface React](../r.md).
