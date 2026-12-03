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
echo   KinePose - procesar un video
echo   (tambien puede arrastrar un video sobre este archivo)
echo ======================================================
"%PY%" -m kinepose --interactivo %1 2>nul
echo.
pause
