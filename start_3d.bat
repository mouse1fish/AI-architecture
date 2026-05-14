@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================
echo STW-TA 3D Model Viewer
echo ==========================================
echo.
echo Starting server...
echo.
echo Main Chat: http://localhost:8000
echo 3D Viewer: http://localhost:8000/3d
echo.
echo ==========================================
python web_chat.py
pause
