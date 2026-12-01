@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem bink launcher: keep every cache/model inside the workspace (never on C:).
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "TEMP=%~dp0.temp"
set "TMP=%~dp0.temp"
set "UV_CACHE_DIR=%ROOT%\.cache\uv"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\.cache\uv-python"
set "PIP_CACHE_DIR=%ROOT%\.cache\pip"
set "HF_HOME=%ROOT%\.cache\hf"
set "HF_HUB_CACHE=%ROOT%\.cache\hf"
set "TORCH_HOME=%ROOT%\.cache\torch"
set "BINK_LOG_LEVEL=INFO"
if not exist "%~dp0.temp" mkdir "%~dp0.temp"
".venv\Scripts\python.exe" control.py
if errorlevel 1 pause
