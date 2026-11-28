@echo off
title VolleyTactix AI - Ball & Player Tracking Pipeline (Zero Connection Lines)
echo =========================================================================
echo       VOLLEYTACTIX AI - BROADCAST BALL & PLAYER TRACKING PIPELINE
echo       (STRICTLY ZERO CONNECTION LINES BETWEEN PLAYERS)
echo =========================================================================
echo.

set PYTHON_EXE="C:\Users\punit\AppData\Local\Programs\Python\Python311\python.exe"

set INPUT_VIDEO=app\static\raw_match_sample.mp4
if not "%~1"=="" (
    set INPUT_VIDEO=%~1
    echo [Input Provided via Drag-and-Drop / Argument]: %INPUT_VIDEO%
) else (
    echo [Default Clean Olympic Match]: %INPUT_VIDEO%
)

set OUTPUT_VIDEO=app\static\outputs\ball_tracking_output.mp4
set TELEMETRY_JSON=app\static\outputs\ball_telemetry.json

echo.
echo Running High-Performance Tracking:
echo   - Clean Player Detection (Corner brackets, role badges, ground rings)
echo   - STRICTLY ZERO CONNECTION LINES BETWEEN PLAYERS
echo   - Metric Ball Velocity (km/h & mph)
echo   - 2D Mini Court Tactical Radar
echo.

%PYTHON_EXE% fyp/ball_tracker.py --input "%INPUT_VIDEO%" --output "%OUTPUT_VIDEO%" --telemetry "%TELEMETRY_JSON%"

echo.
echo =========================================================================
echo Processing Complete!
echo Annotated Video: %OUTPUT_VIDEO%
echo Telemetry Data:  %TELEMETRY_JSON%
echo =========================================================================
pause
