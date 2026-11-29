@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0runtime\python.exe" (
  echo Extract these files into the ORIGINAL FittedFlow release folder.
  echo This file must be next to OPEN_VIEWER.cmd and the runtime folder.
  pause
  exit /b 1
)
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0runtime\python.exe" -X utf8 -B "%~dp0launch_reference_v1.py" stills
if errorlevel 1 echo Rendering failed. Please send the last lines of this window.
pause
