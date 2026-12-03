@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
set "GLOG_minloglevel=2"
set "TF_CPP_MIN_LOG_LEVEL=2"
set "PY=.venv\Scripts\python.exe"
set "LOG=prueba_log.txt"
if not exist "%PY%" (
  echo Primero haga doble clic en scripts\instalar_kinepose.bat
  pause
  exit /b 1
)
echo KinePose - prueba %DATE% %TIME% > "%LOG%"
echo ======================================================
echo   KinePose - prueba rapida
echo ======================================================
echo [1/2] Pruebas unitarias...
"%PY%" -m pytest tests -q -p no:cacheprovider >> "%LOG%" 2>&1
if errorlevel 1 (echo       FALLARON - revise %LOG%) else (echo       OK)
echo [2/2] Procesando el video de ejemplo data\videos\sentadilla_sesion1.mp4 ...
"%PY%" -m kinepose data\videos\sentadilla_sesion1.mp4 --paciente P000 --ejercicio sentadilla --fecha 2026-10-01 >> "%LOG%" 2>&1
if errorlevel 1 (
  echo       ERROR - revise %LOG%
  echo [ERROR] main >> "%LOG%"
) else (
  echo       OK - se abre la carpeta de resultados
  echo [OK] PRUEBA COMPLETA >> "%LOG%"
  start "" explorer "resultados\P000\sentadilla"
)
echo.
echo Detalle completo en %LOG%
pause
