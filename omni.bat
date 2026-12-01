@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo omni: this folder has no .venv yet.
  echo From this directory, run:
  echo   python -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -e .
  echo.
  pause
  exit /b 1
)

if "%~1"=="" (
  "%PY%" -m harness.cli
) else (
  "%PY%" -m harness.cli %*
)

set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo omni exited with code %RC%.
  pause
)
exit /b %RC%
