"""Entry point of the v2 inspection API: ``uvicorn app.api_v2:app``.

Configuration by environment (docs/ENGINEERING_GUIDE.md): LIGHTSHIFT_STORE_DIR (calibration store,
shared by all workers), LIGHTSHIFT_API_TOKEN (required to calibrate), LIGHTSHIFT_MODEL (``toy`` mock by
default; ``patchcore`` = real WRN50, with LIGHTSHIFT_BANK_ARTIFACT written by scripts/export_bank_artifact.py).
"""
from lightshift.service.api import create_app

app = create_app()
