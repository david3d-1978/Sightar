@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\py314\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -u -m apps.gateway.server %*
if errorlevel 1 pause
