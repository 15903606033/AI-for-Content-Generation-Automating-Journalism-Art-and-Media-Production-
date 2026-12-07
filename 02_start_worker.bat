@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "ROOT=%CD%"
title UniGen-Media experiment worker (close to stop)
if not exist ".venv\Scripts\python.exe" (
  echo Run 01_setup.bat first.
  pause
  exit /b 1
)
"%ROOT%\.venv\Scripts\python.exe" -u code\worker.py
pause
