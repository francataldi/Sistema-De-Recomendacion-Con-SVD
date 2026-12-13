@echo off
chcp 65001 > nul
REM Entrena el catalogo MODERNO (MovieLens 32M) y guarda modelo\modelo_moderno.pkl
REM La primera vez descarga el dataset (~240 MB). Tarda varios minutos.
REM Se le pueden pasar opciones, por ejemplo:  entrenar_moderno.bat --rapido
REM Python: el .venv del repo si existe; si no, el de Anaconda; si no, el del PATH.
cd /d %~dp0
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if exist .venv\Scripts\python.exe set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import surprise, pandas, sklearn" 2> nul
if errorlevel 1 (
    echo No encuentro un Python con surprise, pandas y scikit-learn: %PY%
    echo Instala las dependencias con: pip install -r requirements.txt
    pause
    exit /b 1
)
"%PY%" entrenar_moderno.py %*
if errorlevel 1 (
    echo El entrenamiento fallo.
    pause
    exit /b 1
)
pause
