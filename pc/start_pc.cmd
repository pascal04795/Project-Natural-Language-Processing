@echo off
rem Double-click: sets up the PC and runs the GPU part (see run_on_pc.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_on_pc.ps1"
pause
