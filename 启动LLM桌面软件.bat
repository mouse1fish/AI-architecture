@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -u stw_llm_desktop.py
