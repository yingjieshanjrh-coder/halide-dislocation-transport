@echo off
rem Double-click to start (or resume) the full workflow.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\run.ps1"
pause
