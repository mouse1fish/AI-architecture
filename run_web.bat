@echo off
echo ==========================================
echo STW-TA Web Chat System
echo ==========================================
echo.

echo Cleaning up old processes...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000') do (
    taskkill /F /PID %%a 2>nul
)

timeout /t 1 /nobreak >nul

echo Starting server...
echo Open browser: http://localhost:8000
echo.

python web_chat.py

pause
