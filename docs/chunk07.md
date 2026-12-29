# Chunk 07 of 10: Section 6, "Architecture logicielle et livrables" (page 3)

**Verdict: good tool choices and a complete list of deliverables. But the pipeline mixes two separate flows, and `/calibrate` is not specified enough to be safe.**

1. ❌ **The pipeline is drawn as one line.** You need two flows: building (offline) and prediction (online).
2. ❌ **B2 needs the *full* source statistics**, saved before the coreset. The bank alone gives wrong ones.
3. ❌ **`/calibrate` can silently break** if the server runs several processes.
4. ⚠️ **The heat map has no guarantee.** B3 only covers the decision for the whole image.
5. ✅ **B3 code with tests is below**, ready to copy. The tests catch the reversed formula of your PDF.

Legend: ✅ confirmed · ⚠️ incomplete · ❌ must change · 🧪 I ran it

## The pipeline

> Données → décalages contrôlés → extraction → banque + coreset (B1) → alignement (B2) → scoring kNN → calibration (B3) → carte de chaleur + décision

| Point | Status | Comment |
|---|---|---|
| Order of the steps | ⚠️ | Correct for a test image, but the bank is not rebuilt for each image. Separate the flows. |
| "Décalages contrôlés (graine fixée)" | ⚠️ | This module serves two purposes: *augment* the bank (B1) and *create* the shifted tests. Use two configurations, so that a tested family is never in the bank (chunk 05). |
| B2 after the bank | ❌ 🧪 | B2 needs the mean and standard deviation of the source. The coreset deliberately keeps extreme patches, so its statistics are distorted: in my toy example, the standard deviation is 18 % too high and the mean is off by 0.29 standard deviations. Compute them on **all** source patches and store them. |
| Calibration before the decision | ✅ | Correct. |
| Heat map | ⚠️ | B3 calibrates the *image* score. State in the interface that the coloured zones are indicative. |

**Corrected pipeline:**

```
OFFLINE (once per product)
  source images → [B1 augmentation] → features → full statistics (mean, std, covariance)
                                              → coreset → bank
CALIBRATION (once per product and lighting)
  checked target images → group 1 → target statistics (B2)
                        → group 2 → alignment → kNN scores → threshold (B3)
ONLINE (each image)
  image + product + lighting → features → alignment (B2) → kNN score
                             → score > threshold ? → decision + heat map
```

## The API

| Endpoint | Status | What to specify |
|---|---|---|
| `/predict` | ⚠️ | Must receive the product **and** the lighting: B2 and the threshold depend on both. Return `score`, `threshold`, `p_value`, `decision`, `calibration_id` and the heat map. |
| `/calibrate` | ❌ | See below. |
| `/health` | ✅ | Also check that the bank and a calibration are loaded. |
| `/metrics` | ⚠️ | Ambiguous: system metrics (latency, request count) or model metrics (AUROC)? In production there are no labels, so AUROC is impossible. Say "métriques système et dérive des scores". |

### Rules for `/calibrate`

1. **Refuse too few images:** fewer than 19 at α = 5 %, or 9 at α = 10 %. Return an error (HTTP 422) with the minimum number.
2. **Split automatically** into two disjoint groups, one for B2 and one for B3.
3. **Require human confirmation** that all images are normal (chunk 06).
4. **Save a versioned record:** `calibration_id`, date, product, lighting, α, n, scores, threshold, bank version.
5. **Never overwrite.** Create a new calibration, then activate it. This allows you to go back.
6. **Restrict access:** anyone who can calibrate can raise the threshold and hide defects.

### Two FastAPI traps

- **Several processes.** Each worker has [its own separate memory](https://fastapi.tiangolo.com/deployment/concepts/). If the threshold is stored in a Python variable, `/calibrate` updates one worker only, and the others keep the old threshold. Store the calibration in a file or a small database, or use a single worker.
- **`async def` and the model.** Running the network inside an `async def` function blocks the whole server. Declare `/predict` with a normal `def`: FastAPI then [runs it in a thread pool](https://docs.ray.io/en/latest/serve/advanced-guides/asyncio-best-practices.html).

## The web application ✅

The three functions are well chosen. Two improvements:

- **Side-by-side comparison:** also show the score *and* the threshold for each method. This makes your main idea visible: same ranking, wrong threshold.
- **Score drift view:** add an alarm, not only a curve. A simple Mann-Whitney test between the calibration scores and the latest images works 🧪:

| Calibration images | Latest images | False alarms | Detects +0.5 std | Detects +1 std |
|---|---|---|---|---|
| 20 | 50 | 1.4 % | 30 % | 91 % |
| 50 | 100 | 1.0 % | 69 % | 100 % |

A rise in *real defects* also triggers this alarm, so it must ask for a check, never recalibrate alone.

**Demo images:** MVTec AD images are non-commercial (CC BY-NC-SA 4.0). Name the source in the application, and do not put the dataset in the Docker image or the public repository.

## Docker, tests, CI, MLflow

| Element | Status | Comment |
|---|---|---|
| Docker | ✅ | Use the CPU version of PyTorch for the demo: the default one also installs large GPU libraries. |
| Test: metrics on toy cases | ✅ | Include the edge cases: all scores equal, only one class. |
| Test: statistics alignment | ✅ | After alignment, mean and standard deviation must equal the source. Also test a channel with zero variance (division by zero). |
| Test: coverage on simulated data | ✅ 🧪 | Excellent idea. Code below. |
| **Test: no leakage** | ❌ missing | Check that the four groups share no scene ID, and that thresholds do not change when test labels are removed. |
| **Test: reference result** | ❌ missing | Run 1 category from start to end and compare the AUROC with a stored value. Too slow for each commit: run it nightly or by hand. |
| CI | ✅ | Standard runners have no GPU and must not download MVTec AD. Use tiny synthetic images. |
| MLflow | ✅ | Log the Git commit, the configuration, the seed, the image IDs of each group, and the *raw scores*. With the raw scores you can recompute every threshold without a GPU. |
| Reproducibility guide | ✅ | Add the pinned versions, the hash of the pretrained weights, and one command per table of the report. |

## B3 code with its tests 🧪

All four tests pass. I also replaced the formula with the one in your PDF: three of the four tests fail, as they should.

```python
# conformal.py
import math
import numpy as np

def min_calibration_size(alpha: float) -> int:
    return math.ceil(1 / alpha - 1e-9) - 1

def conformal_threshold(scores, alpha: float) -> float:
    """k-th SMALLEST calibration score, k = ceil((n + 1) * (1 - alpha))."""
    s = np.sort(np.asarray(scores, dtype=float))
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("scores must be a 1-D array of finite numbers")
    n = len(s)
    if n < min_calibration_size(alpha):
        raise ValueError(f"alpha={alpha} needs at least {min_calibration_size(alpha)} images, got {n}")
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)   # 1e-9: protects against float rounding
    return float(s[k - 1])

def p_value(score: float, scores) -> float:
    s = np.asarray(scores, dtype=float)
    return (1 + int((s >= score).sum())) / (len(s) + 1)

def is_defect(score: float, threshold: float) -> bool:
    return score > threshold                       # strictly greater
```

```python
# test_conformal.py
import math
import numpy as np
import pytest
from conformal import conformal_threshold, is_defect, p_value

def test_known_value():
    assert conformal_threshold(range(1, 20), 0.05) == 19    # n = 19 -> the maximum
    assert conformal_threshold(range(1, 101), 0.05) == 96

@pytest.mark.parametrize("n, alpha", [(5, 0.05), (18, 0.05), (8, 0.10)])
def test_refuses_too_few_images(n, alpha):
    with pytest.raises(ValueError):
        conformal_threshold(range(n), alpha)

@pytest.mark.parametrize("n, alpha", [(19, 0.05), (20, 0.05), (50, 0.10)])
def test_false_positive_rate(n, alpha):
    rng, runs = np.random.default_rng(0), 20000
    cal, new = rng.lognormal(size=(runs, n)), rng.lognormal(size=runs)
    fpr = np.mean([is_defect(x, conformal_threshold(c, alpha)) for c, x in zip(cal, new)])
    margin = 4 * math.sqrt(alpha * (1 - alpha) / runs)
    assert fpr <= alpha + margin                    # the guarantee
    assert fpr >= alpha - 1 / (n + 1) - margin      # the threshold is not too high

def test_p_value_gives_same_decision():
    rng = np.random.default_rng(1)
    for _ in range(5000):
        n = int(rng.integers(19, 60))
        c, x = rng.normal(size=n), rng.normal(1)
        assert is_defect(x, conformal_threshold(c, 0.05)) == (p_value(x, c) <= 0.05 + 1e-12)
```

## Deliverables

| Deliverable in the PDF | Status | Comment |
|---|---|---|
| Targeted literature review | ✅ | Must include the 2026 papers found in chunks 01 to 05. |
| Data documentation | ✅ | Add the shift parameters and the list of image IDs per group. |
| Code, experiment log | ✅ | |
| Report, about 8 pages | ✅ | Matches the target: [CVPR 2027](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) and the [VAND workshop (2025 edition)](https://sites.google.com/view/vand30cvpr2025) use 8 pages, references not counted. |
| Reproducible repository, demo | ✅ | |
| **Pre-registered hypotheses** | ❌ missing | Dated document on OSF or Zenodo (chunk 06). |
| **LLM usage statement** | ❌ missing | CVPR 2027 makes it [mandatory](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines). Keep a short log of how you use AI tools, from now on. Check your school's rule too. |

## Priority if time is short

The science needs `conformal.py`, the tests and the raw scores. The web application does not change any result. Do it last, with one page only.

## Corrected text (ready to paste)

> **Hors ligne** : images sources → augmentation (B1) → extraction de caractéristiques → statistiques complètes de la source + coreset → banque mémoire.
> **Calibration** (par produit et par éclairage) : images cibles vérifiées → deux groupes disjoints → statistiques cibles (B2) et seuil conforme (B3).
> **En ligne** : image → caractéristiques → alignement (B2) → score kNN → comparaison au seuil → décision + carte de chaleur (indicative, sans garantie au niveau des pixels).
>
> **API FastAPI** : `/predict` (image, produit, éclairage ; renvoie score, seuil, p-valeur, décision et identifiant de calibration), `/calibrate` (refuse un nombre d'images insuffisant, sépare B2 et B3, enregistre une version persistante), `/health`, `/metrics` (métriques système et dérive des scores).
>
> **Application web** : sélection d'un éclairage, comparaison côte à côte PatchCore vs méthode proposée avec score et seuil, vue de dérive des scores avec alerte demandant une vérification humaine.
>
> **Qualité logicielle** : Docker (version CPU pour la démonstration), tests (métriques sur cas jouets, alignement de statistiques, garantie de couverture sur données simulées, absence de fuite entre les groupes), CI sur images synthétiques, suivi MLflow avec scores bruts, guide de reproductibilité.
>
> **Livrables** : revue de littérature ciblée, hypothèses déposées avant les expériences, documentation des données, code, journal d'expériences, rapport au format article (≈ 8 pages hors références), déclaration d'usage des outils d'IA, dépôt reproductible, démonstration.

## Coverage

The documentation pages came to me as search excerpts. I ran the B3 code and the simulations, but not a FastAPI server or a Docker image. The two code blocks above were run as they stand with `pytest`: 8 cases, all passed.
