@echo off
rem Double-click: MD at 450 K for Li3ScCl6 and Li3ErCl6 (resumable).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\mobility.ps1"
pause
