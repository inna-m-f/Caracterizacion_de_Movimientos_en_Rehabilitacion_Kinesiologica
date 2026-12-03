@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
set "GLOG_minloglevel=2"
set "TF_CPP_MIN_LOG_LEVEL=2"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Primero haga doble clic en scripts\instalar_kinepose.bat
  pause
  exit /b 1
)
echo ======================================================
echo   KinePose - interfaz web local
echo   Se abrira el navegador en http://127.0.0.1:8766
echo   NO cierre esta ventana mientras use KinePose.
echo   Para terminar, cierre esta ventana.
echo ======================================================
"%PY%" -m kinepose.servidor_kinepose
pause
