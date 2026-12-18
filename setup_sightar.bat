@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
where uv >nul 2>&1 || (echo Install uv and Git first. & exit /b 1)
if /i "%~1"=="--verify" (
    uv run --offline --no-project --python 3.14 scripts/setup_sightar.py %*
) else (
    uv run --no-project --python 3.14 scripts/setup_sightar.py %*
)
exit /b %errorlevel%
