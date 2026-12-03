@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Primero haga doble clic en scripts\instalar_kinepose.bat
  pause
  exit /b 1
)
echo ======================================================
echo   KinePose - comparar dos sesiones del mismo paciente
echo ======================================================
"%PY%" -m kinepose.comparar_sesiones --interactivo
echo.
pause
