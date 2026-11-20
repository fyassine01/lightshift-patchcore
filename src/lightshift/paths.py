"""Centralized filesystem paths for the LightShift-PatchCore repository."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

# Versioned reference artifacts (splits & frozen pilot memory bank)
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SPLITS_DIR = ARTIFACTS_DIR / "splits"
BOTTLE_SPLITS_CSV = SPLITS_DIR / "bottle_splits_seed42.csv"
MODELS_DIR = ARTIFACTS_DIR / "models"
BOTTLE_BANK_NPY = MODELS_DIR / "bottle_bank.npy"
BOTTLE_STATS_NPZ = MODELS_DIR / "bottle_stats.npz"

# Versioned experimental result tables and lightweight examples
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_PILOT_DIR = RESULTS_DIR / "pilot"
RESULTS_MULTI_DIR = RESULTS_DIR / "multicategory"
RESULTS_PIXEL_DIR = RESULTS_DIR / "pixel"
RESULTS_GRID_DIR = RESULTS_DIR / "grid_sensitivity"
RESULTS_GRID_B3_DIR = RESULTS_GRID_DIR / "b3"
RESULTS_COMPACT_DIR = RESULTS_DIR / "compact"
RESULTS_STATS_DIR = RESULTS_DIR / "stats"

# Documentation & generated scientific report
DOCS_DIR = ROOT_DIR / "docs"
REPORT_PDF = DOCS_DIR / "Rapport_LightShift_PatchCore.pdf"

# Web application static assets
APP_DIR = ROOT_DIR / "app"
STATIC_DIR = APP_DIR / "static"
INSPECTION_HTML = STATIC_DIR / "inspection.html"

# Local unversioned caches and MLflow runs (git-ignored)
OUTPUTS_DIR = ROOT_DIR / "outputs"
COMPACT_CACHE_DIR = OUTPUTS_DIR / "compact"
MLRUNS_DIR = OUTPUTS_DIR / "mlruns"
