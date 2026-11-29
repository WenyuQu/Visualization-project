@echo off
setlocal
set "PYTHONHOME="
set "PYTHONPATH="
start "" "%~dp0runtime\pythonw.exe" "%~dp0launch.py"
