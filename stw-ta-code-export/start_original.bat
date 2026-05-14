@echo off
chcp 65001 >nul
echo ============================================
echo STW-TA Original Chat System
echo ============================================
echo.

cd /d "%~dp0"

cd stw-ta-python\python

echo Starting Web Server...
echo Open browser: http://localhost:8000
echo.
echo Press Ctrl+C to stop
echo.

python stw_ta\server.py

pause
