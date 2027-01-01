# Engineering guide: methods, API v2, web interface, MLOps

Status: **development.** The checks described here use synthetic data, and no number they produce is
experimental evidence. Real-image results are exploratory and kept apart: [results](../results/README.md).
Overview with a diagram: [ARCHITECTURE.md](ARCHITECTURE.md). The frozen protocol
(`docs/PROTOCOL.md`, v2.2) and the Milestone 3 plan (revision 7) are not changed by this work.

## 1. What is where

| Area | Files | Notes |
|---|---|---|
| B1 invariant bank | `src/lightshift/methods/invariant_bank.py` | Protocol shift families, leave one family out, **same number of patches** as vanilla (`coreset_with_budget` reproduces the authors' coreset exactly at the vanilla budget) |
| B2 alignment | `src/lightshift/methods/alignment.py` | `b2a` per channel, `b2b` instance normalisation, `b2c` covariance (target → source) with an explicit shrinkage; source statistics from all source patches, before the coreset |
| B3 conformal threshold | `src/lightshift/methods/threshold.py` | Wraps `lightshift.conformal` (unchanged); refuses reused images; FPR distribution Beta(n+1−k, k); coverage diagnostics with LOW SAMPLE; exchangeability record; Mann-Whitney drift alarm |
| B4 adapter (optional) | `src/lightshift/methods/adapter.py` | Interface, zero-initialised residual module, InfoNCE loss, collapse diagnostic. **Not trained** |
| Comparison interface | `src/lightshift/methods/pipeline.py` | `MethodSpec` (B1 × B2 × B3 [× B4], plus `correction` T1–T3 and `threshold_rule` B3 / B3-tol / T4), `Detector` with the offline / calibration / online flows, `PatchCoreBackbone` adapter |
| Baselines T1–T4, B3-tol, B2m | `src/lightshift/methods/baselines.py`, `alignment.MixedAlignment` | T1 target-only bank, T2 source bank + target patches, T3 grey-world / histogram matching before the network, T4 mean + 3 std; B3-tol (P19) a separate method; B2m exploratory, outside the 16-combination ablation and refused by the API. T1/T2 bank rule and the B2m weight have **no default** (docs/DECISIONS_PENDING.md) |
| Synthetic data | `src/lightshift/methods/toy.py` | Procedural textures and a toy backbone; for tests, demo and mock API only |
| QR3–QR6, baselines, P3 | `configs/study_next.toml` (draft), `src/lightshift/study/`, `experiments/next_study.py` | Cell definitions with NOT RUN reasons, the P3 equal-budget rule (`design.allocation`), the P3/P4 allocation study and a P8 **synthetic dry run** (never writes `configs/visa_selection.json`), record schema, synthetic runners, tables; real datasets are refused |
| Ablations A2 (coreset size) and A4 (single-family B1 banks) | same files, groups `a2-coreset` and `a4-b1-family` | `Cell.coreset_percentage` and `Cell.b1_families` (unset: same behaviour as before). Their records also hold the bank's size in vectors and bytes, and the families really in it. Validation refuses a bank of the wrong size or scored on a family it contains. The detector cache key holds every fitting parameter: **add any new one to `runner._Cache`** |
| External comparators, **interface only** | `src/lightshift/study/comparators.py` | Request, raw scores, study record; no external method is included or run ([COMPARATORS.md](COMPARATORS.md)) |
| Secondary metrics (P10) | `src/lightshift/secondary_metrics.py`, option `--secondary-metrics` | AP with the defect rate, F1 at the method's own threshold, AU-PRO at 0.30 and 0.05. Undefined values are `None` with a reason. Definitions: [METRICS.md](METRICS.md). Without the option, records do not change |
| Ablation A1 (layers) | group `a1-layers`, `toy.ToyLayeredBackbone`, `experiments/layer_bank_memory.py` | `Cell.layers` selects layer2, layer3 or both. The number of bank vectors is counted on the reference setting (both layers) and passed as `Detector(bank_budget=…)`. Records add the vector dimension, the candidate patches and bytes before the coreset, the patches scored per image, and a hash of the split. Its toy network is not the one of the other groups: do not compare their numbers |
| API v2 | `src/lightshift/service/`, `app/api_v2.py` | The v1 bottle demo (`app/service.py`) is kept unchanged |
| Web interface | `app/static/v2/` | Static HTML/CSS/JS, French, served by the API |
| Tracking | `src/lightshift/tracking.py` | MLflow if installed, otherwise local JSON runs with the same calls |
| Deployment | `docker/api.Dockerfile`, `docker-compose.yml`, `requirements-api.txt` | CPU-only torch |
| Demo | `scripts/demo_synthetic.py`, `scripts/smoke_multiworker.py` | Whole chain on synthetic data, and a 2-worker server check; both run in the `synthetic-demo` workflow |
| Decision evidence | `experiments/decision_evidence.py`, `docs/DECISIONS_PENDING.md` | Evidence for the open scientific decisions; decides nothing |

## 2. Install and test

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-service.txt -r requirements-test.txt
.venv\Scripts\python -m pip install --no-build-isolation --no-deps -e .
.venv\Scripts\python -m unittest discover -s tests -t . -v
```

MLflow is optional (`pip install mlflow`); without it, tracking uses the local JSON backend.

## 3. Run the API and the web interface locally

```powershell
$env:LIGHTSHIFT_API_TOKEN = "<choose a secret>"
$env:LIGHTSHIFT_STORE_DIR = "outputs\service_store"     # git-ignored
.venv\Scripts\python -m uvicorn app.api_v2:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 (interface) or http://127.0.0.1:8000/docs (OpenAPI).

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `image` (base64), `product`, `lighting`, optional `calibration_id`. Returns `baseline` (source threshold) and `adapted` (B2 + B3 of the active calibration), each with `method`, `score`, `threshold`, `p_value`, `decision`, `calibration_id` and an indicative heat map; plus `model` (name, version, `mock`), `mock_model`, `model_notice` and latency |
| `POST /calibrate` | Header `X-API-Token`. `product`, `lighting`, `images`, `b2_variant`, optional `n_correction`, `alpha` (0.10 only), `confirmed_normal: true`, `operator`. Splits the images into disjoint B2 and B3 groups; HTTP 422 with the minimum below ⌈1/α⌉−1 calibration images; 409 if an image built the model; writes a new immutable record and activates it |
| `GET /health` | Model, bank, store, active calibrations; `degraded` while no calibration is active |
| `GET /metrics` | Request counts and latency (per worker), score-drift alarm per active calibration (no labels, so no AUROC) |
| `GET /calibrations`, `GET /calibrations/{id}`, `POST /calibrations/{id}/activate` | Versions; re-activating an older calibration is the rollback |
| `GET /drift` | Per-channel feature drift and score distributions of a calibration |
| `GET /history` | Logged predictions (scores and image hash, never the image) |
| `GET /demo/*`, `GET /evaluation/synthetic` | Mock model only: synthetic samples and a synthetic comparison table |

Several workers are safe: calibrations and activations are files in `LIGHTSHIFT_STORE_DIR`, re-read on
each request; records are created in exclusive mode and never overwritten. On Windows, `os.replace` of the active
pointer and its concurrent reads can fail with `PermissionError` (WinError 5) while another worker holds the file
open; `service/store.py` retries those calls (`RETRY_ATTEMPTS` × `RETRY_DELAY_S`, 100 × 10 ms) and re-raises after
the last attempt, so a persistent error is never hidden (`tests/test_service_api_v2.py::StoreRetryTests`).

`scripts/smoke_multiworker.py` checks the store with real servers: every server must answer with the same active
calibration and score. `--topology workers` (default, what CI runs on Linux) starts one `uvicorn --workers 2`;
`--topology processes` starts N single-worker servers on N ports sharing one store. Server output goes to log
files (never to pipes, which can block on an orphaned worker), the whole process tree is stopped at the end, and
the log tails are part of a FAIL result. **Known Windows limitation:** `uvicorn --workers 2` on Windows fails
intermittently at start-up (2 of 7 runs on 2026-12-30: the second worker's `sock.listen` raises WinError 10022),
a uvicorn/Windows socket-sharing race, not a store defect; use `--topology processes` on Windows.

**Mock model guard.** The default model is a mock on synthetic textures. Its method labels never contain
"PatchCore"; every response carries `mock_model: true` and a notice, and the interface shows it. A model can be
declared real only with the authors-matched `PatchCoreBackbone`: a toy backbone or the synthetic product with
`is_mock=False` is refused at construction (`tests/test_service_api_v2.py`).

**Demonstration settings guard.** α is fixed at the protocol value 0.10 (`Settings.allowed_alphas`; other
values → 422). The B2/B3 split without `n_correction` (n_cal = max(9, ⌈n/2⌉)) is a DEMONSTRATION default
used only by the mock model; a non-mock model needs `n_correction` in the request or a frozen QR3/P3
allocation in `Settings.frozen_allocation`, otherwise 422. The B2c shrinkage 0.1 is a demo value
(`b2c_shrinkage_status = "demo"`); a non-mock model refuses B2c until it is `"frozen"`. Every calibration
records `allocation_rule`, `b2c_shrinkage` and `b2c_shrinkage_status`. See docs/DECISIONS_PENDING.md.

## 4. Docker and Compose

```powershell
$env:LIGHTSHIFT_API_TOKEN = "<choose a secret>"
docker compose up --build                       # API + interface on 127.0.0.1:8000
docker compose --profile tracking up            # adds an MLflow server on 127.0.0.1:5000
```

The image contains the source code and the static interface only: no dataset, no weights, no results.
**Never built on the development machine** (the build pulls base images and needs an authorization); only
`docker compose config` was checked. The MLflow image tag `v2.6.0` matches the local validation version
named in `docs/REPRODUIRE.md` and is not verified here.

## 5. Tracking and reproducibility

`lightshift.tracking.Tracker(backend, root)` starts runs that already carry the run record of
`lightshift.runlog` (commit, dirty flag, configuration and its SHA-256, seed, image IDs per group,
versions, hardware). Raw scores are logged as artifacts so that every threshold can be recomputed.

```powershell
.venv\Scripts\python experiments\next_study.py --plan                      # cell counts of the draft design
.venv\Scripts\python experiments\next_study.py --qr all --out outputs\next_study --draws 2
.venv\Scripts\python experiments\next_study.py --qr a2-coreset --seeds 0 1 2 3 4 --out outputs\a2   # ablations: one draw per seed
.venv\Scripts\python experiments\layer_bank_memory.py --out outputs\layer_bank_memory.json   # WRN50, random weights
.venv\Scripts\python scripts\demo_synthetic.py --out outputs\demo
```

`--dataset` accepts only `synthetic`; any benchmark name is refused (exit code 2).

## 6. The real model

The API talks only to the `InspectionModel` interface (`src/lightshift/service/models.py`): `features`,
`score`, `describe`, the full source statistics, the source threshold and the SHA-256 of every image used
to build the model. A real model is a `DetectorModel` around a fitted
`lightshift.methods.pipeline.Detector` with `PatchCoreBackbone`.

Since 1 January 2027 `LIGHTSHIFT_MODEL=patchcore` serves the real WRN50 with an **exploratory** VisA bank:

```powershell
.venv\Scripts\python scripts\export_bank_artifact.py --object pcb1 --output outputs\artifacts\pcb1.npz
$env:LIGHTSHIFT_MODEL = "patchcore"
$env:LIGHTSHIFT_BANK_ARTIFACT = "outputs\artifacts\pcb1.npz"
```

then start the server as in section 3. The artifact holds the bank, the source statistics, the source calibration
scores and the SHA-256 of the images used; a damaged file, another backbone or another alpha is refused. The
product name is `visa-pcb1`. B2c stays refused (its shrinkage is not frozen), and B2a needs an explicit
`n_correction`. The heatmap is drawn on the centred crop that WRN50 sees: a defect outside this crop is invisible.
For the bottle demonstration, `scripts/prepare_bottle_demo.py --photos <folder outside the repository>` builds
`outputs/artifacts/bottle.npz` (product `mvtec-bottle`) and the calibration and test photos. It needs MVTec AD.
The API itself does not validate the model; see [RAPPORT_VISA_EXPLORATOIRE.md](RAPPORT_VISA_EXPLORATOIRE.md).
