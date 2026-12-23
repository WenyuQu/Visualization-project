@echo off
rem Run from an empty local build directory in an x64 Native Tools prompt.
rem Optional first argument is the Python executable with the viewer packages.
setlocal
set "py=%~1"
if not defined py set "py=%~dp0..\..\..\runtime\python.exe"
"%py%" -I -B -X utf8 "%~dp0precompile_styles.py" style_bytecode.inc || exit /b 1
cl /nologo /O2 /std:c++17 /EHsc /MT /LD /DULM_STYLE_BANK /I. "%~dp0style_bank.cpp" "%~dp0studio_d3d11.cpp" "%~dp0layer_d3d11.cpp" "%~dp0spectral_d3d11.cpp" "%~dp0macro_d3d11.cpp" /link /OUT:styles_d3d11.dll d3d11.lib dxgi.lib d3dcompiler.lib opengl32.lib || exit /b 1
echo Copy styles_d3d11.dll beside the rendering modules when tests pass.
