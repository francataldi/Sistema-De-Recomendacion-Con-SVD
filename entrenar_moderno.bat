@echo off
chcp 65001 > nul
REM Entrena el catalogo MODERNO (MovieLens 32M) y guarda modelo\modelo_moderno.pkl
REM La primera vez descarga el dataset (~240 MB). Tarda varios minutos.
REM Se le pueden pasar opciones, por ejemplo:  entrenar_moderno.bat --rapido
cd /d %~dp0
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python entrenar_moderno.py %*
pause
