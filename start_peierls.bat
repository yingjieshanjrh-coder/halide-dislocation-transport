@echo off
rem Double-click: Peierls barriers of Li3InCl6, Li3ScCl6 and Li3ErCl6 (resumable).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\peierls.ps1"
pause
