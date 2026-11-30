@echo off
cd /d "%~dp0"
py -3.12 -m pip install scikit-learn && py -3.12 entrenar_ampliado.py
pause
