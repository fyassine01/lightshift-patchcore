@echo off
rem Starts the Streamlit demo. LIGHTSHIFT_STREAMLIT_PYTHON may name another Python (docs/STREAMLIT_DEMO.md).
setlocal
cd /d "%~dp0.."
if not defined LIGHTSHIFT_STREAMLIT_PYTHON set "LIGHTSHIFT_STREAMLIT_PYTHON=D:\LightShift-demo\venv\Scripts\python.exe"
if not exist "%LIGHTSHIFT_STREAMLIT_PYTHON%" (
  echo Environnement Streamlit introuvable : %LIGHTSHIFT_STREAMLIT_PYTHON%
  echo Branchez le disque D: ou suivez docs\STREAMLIT_DEMO.md pour le creer.
  pause
  exit /b 1
)
"%LIGHTSHIFT_STREAMLIT_PYTHON%" -m streamlit run app/streamlit_demo/main.py --server.address localhost
