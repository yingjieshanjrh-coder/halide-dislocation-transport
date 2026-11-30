@echo off
rem Double-click: optional MD cross-check at 450 K with SevenNet-0 (resumable).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\crosscheck_md.ps1"
pause
