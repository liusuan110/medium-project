@echo off
chcp 65001 >nul
cd /d %~dp0\..
if exist .venv\Scripts\python.exe (
    set PYTHONPYCACHEPREFIX=%cd%\.pycache
    .venv\Scripts\python.exe scripts\dev_launcher.py %*
) else (
    set PYTHONPYCACHEPREFIX=%cd%\.pycache
    python scripts\dev_launcher.py %*
)
