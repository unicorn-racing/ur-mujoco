@echo off
rem Double-click me. All the work is in install_windows.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1" %*
pause
