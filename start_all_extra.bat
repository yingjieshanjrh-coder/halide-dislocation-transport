@echo off
rem Double-click: all remaining calculations (SevenNet check, replicas, SevenNet MD, core tracking). Resumable.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\all_extra.ps1"
pause
