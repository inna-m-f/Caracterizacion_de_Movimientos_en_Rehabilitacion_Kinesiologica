@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "LOG=instalacion_log.txt"
echo KinePose - instalacion %DATE% %TIME% > "%LOG%"
echo ======================================================
echo   KinePose - instalacion del entorno (solo una vez)
echo ======================================================
echo.

rem MediaPipe 0.10.21 (la version del proyecto) existe solo para Python 3.9 a 3.12.
set "PYSEL="
for %%V in (3.12 3.11 3.10) do (
  if not defined PYSEL (
    py -%%V -c "import sys" >nul 2>&1 && set "PYSEL=%%V"
  )
)
if not defined PYSEL (
  echo [ERROR] No se encontro Python 3.10, 3.11 o 3.12.
  echo         Instale Python 3.12 desde https://www.python.org/downloads/ y vuelva a ejecutar.
  echo [ERROR] sin Python 3.10-3.12 >> "%LOG%"
  pause
  exit /b 1
)
echo Python encontrado: %PYSEL%
echo Python %PYSEL% >> "%LOG%"

if not exist ".venv\Scripts\python.exe" (
  echo Creando entorno virtual .venv ...
  py -%PYSEL% -m venv .venv >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] No se pudo crear el entorno. Revise %LOG%
    pause
    exit /b 1
  )
)

echo Descargando e instalando dependencias. Puede tardar varios minutos...
".venv\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG%" 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt pytest >> "%LOG%" 2>&1
".venv\Scripts\python.exe" -m pip install --no-deps -e . >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [ERROR] Fallo la instalacion de dependencias. Revise %LOG%
  echo [ERROR] pip >> "%LOG%"
  pause
  exit /b 1
)

set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -c "import mediapipe, cv2, numpy, scipy, matplotlib, PIL, kinepose; print('mediapipe', mediapipe.__version__, '| opencv', cv2.__version__, '| numpy', numpy.__version__)" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [ERROR] Las librerias no cargan. Revise %LOG%
  echo [ERROR] import >> "%LOG%"
  pause
  exit /b 1
)
echo [OK] INSTALACION COMPLETA >> "%LOG%"
echo.
echo [OK] Instalacion completa. Ahora haga doble clic en scripts\probar_kinepose.bat
echo.
pause
