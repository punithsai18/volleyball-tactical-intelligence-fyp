@echo off
title VolleyTactix AI - Mobile App Launcher
if exist "C:\Program Files\nodejs\node.exe" (
    set "PATH=C:\Program Files\nodejs;%PATH%"
)
cd /d "%~dp0react-native-app"
call START_MOBILE_APP.bat
