@echo off
chcp 65001 >nul
title 关闭 STW-TA 2.0

echo.
echo  正在关闭 STW-TA 2.0...
echo.

echo  [1] 发送关闭请求...
powershell -Command "try { $r = Invoke-WebRequest -Uri 'http://localhost:8000/api/shutdown' -TimeoutSec 5 -UseBasicParsing; Write-Host '  服务器已响应关闭请求' } catch { Write-Host '  服务器未响应(可能已关闭)' }"

echo.
echo  [2] 强制清理残留进程...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo  终止进程 PID: %%a
    taskkill /F /PID %%a >nul 2>&1
)

echo.
echo  [3] 清理Python进程(仅限本项目的)...
for /f "tokens=2" %%a in ('tasklist /FI "IMAGENAME eq python.exe" /FO LIST ^| findstr "PID"') do (
    wmic process where "ProcessId=%%a" get CommandLine 2>nul | findstr "stw_ta_v2_server" >nul && (
        echo  终止STW-TA进程 PID: %%a
        taskkill /F /PID %%a >nul 2>&1
    )
)

echo.
echo  STW-TA 2.0 已关闭。
echo.
pause
