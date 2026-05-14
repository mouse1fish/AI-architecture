@echo off
chcp 65001 >nul
echo ============================================
echo STW-TA CLI Chat
echo ============================================
echo.

cd /d "%~dp0"

cd stw-ta-python\python

python stw_ta\cli.py

pause
