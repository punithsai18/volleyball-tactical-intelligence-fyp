@echo off
title VolleyTactix AI - Mobile App Launcher (Expo)
color 0B
echo ==============================================================================
echo       VOLLEYTACTIX AI - REACT NATIVE / EXPO MOBILE APPLICATION
echo ==============================================================================
echo.
cd /d "%~dp0"

if exist "C:\Program Files\nodejs\node.exe" (
    set "PATH=C:\Program Files\nodejs;%PATH%"
)

where node >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Node.js is not detected on your system or in your PATH.
    echo.
    echo To run this React Native app, please install Node.js LTS:
    echo   1. Quick install via Windows terminal:
    echo      winget install OpenJS.NodeJS.LTS
    echo   2. Or download installer directly from:
    echo      https://nodejs.org/
    echo.
    pause
    exit /b 1
)

echo [1/3] Node.js detected:
node -v
call npm -v
echo.

if not exist "node_modules\" (
    echo [2/3] Installing dependencies (expo, react-native, expo-av, etc.)...
    call npm install --legacy-peer-deps
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to install npm packages.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Dependencies verified in node_modules.
)

echo.
echo [3/3] Starting Expo Development Server...
echo.
echo Scan the QR code displayed with the "Expo Go" app on your iOS or Android phone!
echo Press 'w' in the terminal to preview in Web Browser.
echo Press 'a' to run in Android Emulator.
echo.
call npx expo start

pause
