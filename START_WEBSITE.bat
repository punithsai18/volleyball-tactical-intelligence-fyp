@echo off
title VolleyTactix AI - Tactical Intelligence Web App
echo =========================================================================
echo               VOLLEYTACTIX AI - TACTICAL INTELLIGENCE
echo =========================================================================
echo.
echo Starting FastAPI Web Server with 13 Tactical Models...
echo.
echo Access the dashboard:
echo   - Local PC:       http://localhost:8000
echo   - Loopback:       http://127.0.0.1:8000
echo   - Local Wi-Fi/LAN: http://10.12.186.78:8000
echo.

start "" "http://localhost:8000"
"C:\Users\punit\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
pause
