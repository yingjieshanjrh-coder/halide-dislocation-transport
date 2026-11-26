@echo off
rem Double-click: Peierls barriers of Li3InCl6, Li3YCl6 and Li2ZrCl6 (resumable).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\peierls.ps1"
pause
