@echo off
chcp 65001 >nul
title STW-TA Server - 3D Model Viewer
cd /d "%~dp0"

echo.
echo  ================================================
echo   STW-TA 3D Model Memory System
echo  ================================================
echo.
echo   Main Chat:    http://localhost:8000
echo   3D Viewer:    http://localhost:8000/3d
echo.
echo  ================================================
echo.
echo  Starting server...
echo  (Auto cleanup port 8000 if occupied)
echo.

python -u web_chat.py

echo.
echo  Server stopped.
echo.
pause
