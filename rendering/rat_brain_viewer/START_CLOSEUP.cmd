@echo off
call "%~dp0START_VIEWER.cmd" --closeup-overlay %*
exit /b %errorlevel%
