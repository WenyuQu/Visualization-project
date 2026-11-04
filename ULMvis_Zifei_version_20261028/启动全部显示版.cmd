@echo off
setlocal
cd /d "%~dp0"
set "VIEWER_PYTHON=C:\Users\17059\Documents\Codex\ULMvis_Portable_Windows_x64\runtime\pythonw.exe"
if not exist "%VIEWER_PYTHON%" (
  echo Python runtime not found. This shortcut uses the existing local portable runtime.
  pause
  exit /b 1
)
start "" "%VIEWER_PYTHON%" -B "%~dp0scripts\launch_local_viewer.py"
