@echo off
rem Double-click: Peierls barriers again with a second potential (SevenNet-0).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\crosscheck.ps1"
pause
