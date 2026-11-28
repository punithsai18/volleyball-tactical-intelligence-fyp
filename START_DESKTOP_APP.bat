@echo off
title VolleyTactix Offline - Native Core Preview
color 0B
echo ==============================================================================
echo       VOLLEYTACTIX OFFLINE - NATIVE CORE PREVIEW
echo       Local HGB, BoT-SORT, SQLite and PDF export
echo ==============================================================================
echo.
cd /d "%~dp0"

echo Checking for a bundled executable or developer Python environment...
where py >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set "PYTHON_EXE=py -3.11"
) else (
    set "PYTHON_EXE=python"
)

echo [2/2] Launching VolleyTactix AI Desktop Application...
echo.
echo Launching the native Qt offline player analyzer.
echo Core preview: missing OCR/action/LLM assets are shown as unavailable.
call START_OFFLINE_PLAYER_APP.bat
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Encountered an issue running desktop application.
    pause
)
