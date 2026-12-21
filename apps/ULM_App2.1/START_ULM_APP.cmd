@echo off
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
if not exist "%~dp0workspace" mkdir "%~dp0workspace"
"%~dp0runtime\python.exe" -X utf8 -m ulmvis.app.launcher --root "%~dp0workspace"
if errorlevel 1 pause
