@echo off
setlocal
title Rat Brain Microbubble Viewer
chcp 65001 >nul
set "PATH=%~dp0runtime;%SystemRoot%\System32;%SystemRoot%"
"%~dp0runtime\python.exe" -B -X utf8 "%~dp0app\launch.py" %*
if errorlevel 1 (
    echo.
    echo See the message and the log location above.
    echo Press any key to close this window.
    pause >nul
    exit /b 1
)
exit /b 0
