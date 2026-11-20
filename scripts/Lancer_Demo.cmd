@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
    echo Creez l'environnement indique dans docs\REPRODUIRE.md.
    pause
    exit /b 1
)
echo Ouvrez http://127.0.0.1:8765 dans votre navigateur.
echo Pour arreter le serveur, appuyez sur Ctrl+C.
".venv\Scripts\python.exe" -m uvicorn app.service:app --host 127.0.0.1 --port 8765
