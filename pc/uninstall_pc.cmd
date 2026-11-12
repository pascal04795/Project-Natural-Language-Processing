@echo off
rem Double-click: removes what start_pc.cmd installed (see uninstall_pc.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_pc.ps1"
pause
