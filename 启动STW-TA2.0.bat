@echo off
chcp 65001 >nul
title STW-TA 2.0 + LLM Desktop
cd /d "%~dp0"

echo.
echo  ================================================================
echo   STW-TA 2.0 - 仿生认知架构 + LLM桌面软件
echo  ================================================================
echo.
echo   LLM软件:  STW-LLM Desktop (自动启动)
echo   AI聊天:   http://localhost:8000
echo   3D世界:   http://localhost:8000/3d
echo   系统状态: http://localhost:8000/status
echo.
echo  ================================================================
echo.
echo  [1/2] Starting LLM Desktop...
echo.

start "" python -u stw_llm_desktop.py

timeout /t 5 /nobreak >nul

echo  [2/2] Starting STW-TA 2.0 Server (port 8000)...
echo.

python -u stw_ta_v2_server.py

echo.
echo  Server stopped.
echo.
pause
