@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto fin
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt scikit-learn || goto fin
".venv\Scripts\python.exe" entrenar_ampliado.py
:fin
pause
