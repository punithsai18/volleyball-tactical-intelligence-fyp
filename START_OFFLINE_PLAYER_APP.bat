@echo off
setlocal
cd /d "%~dp0"
rem Use the current checkout on this development machine so UI fixes are immediate.
if exist "%LOCALAPPDATA%\Programs\Python\Python311\pythonw.exe" if exist "offline_player_app.py" (
    start "" "%LOCALAPPDATA%\Programs\Python\Python311\pythonw.exe" "%~dp0offline_player_app.py"
    exit /b
)
if exist "dist\player_detection_v3\VolleyTactixOfflineCore\bundle_complete.json" (
    start "" "dist\player_detection_v3\VolleyTactixOfflineCore\VolleyTactixOfflineCore.exe"
    exit /b
)
if exist "dist\player_detection_v2\VolleyTactixOfflineCore\bundle_complete.json" (
    start "" "dist\player_detection_v2\VolleyTactixOfflineCore\VolleyTactixOfflineCore.exe"
    exit /b
)
if exist "dist\VolleyTactixOfflineCore\VolleyTactixOfflineCore.exe" (
    start "" "dist\VolleyTactixOfflineCore\VolleyTactixOfflineCore.exe"
    exit /b
)
where py >nul 2>nul
if %ERRORLEVEL% equ 0 (
    py -3.11 offline_player_app.py
) else (
    python offline_player_app.py
)
if errorlevel 1 pause
