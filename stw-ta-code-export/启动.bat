@echo off
title STW-TA
color 0a

echo ==========================================
echo STW-TA Launcher
echo ==========================================
echo.

echo [1/2] Cleaning old processes...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000') do (
    taskkill /F /PID %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul
echo Done.

echo.
echo [2/2] Starting server...
echo Open browser: http://localhost:8000
echo.
echo ==========================================
echo.

python web_chat.py

echo.
echo ==========================================
if errorlevel 1 (
    echo Failed! Check errors above.
) else (
    echo Server stopped.
)
echo ==========================================
echo.
pause
