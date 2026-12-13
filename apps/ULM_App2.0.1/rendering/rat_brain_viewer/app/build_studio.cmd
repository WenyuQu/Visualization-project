@echo off
rem Run from a fresh build folder in an x64 Native Tools prompt.
setlocal
set "libs=d3d11.lib dxgi.lib d3dcompiler.lib opengl32.lib"
cl /nologo /std:c++17 /O2 /EHsc /MT /LD "%~dp0studio_d3d11.cpp" /link /OUT:"%~dp0studio_d3d11.dll" %libs% || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /MT /LD "%~dp0bead_d3d11.cpp" /link /OUT:"%~dp0bead_d3d11.dll" %libs% || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /MT /LD "%~dp0layer_d3d11.cpp" /link /OUT:"%~dp0layer_d3d11_v2.dll" %libs% || exit /b 1

cl /nologo /std:c++17 /O2 /EHsc /MT /LD "%~dp0spectral_d3d11.cpp" /link /OUT:"%~dp0spectral_d3d11.dll" %libs% || exit /b 1

cl /nologo /std:c++17 /O2 /EHsc /MT /LD "%~dp0macro_d3d11.cpp" /link /OUT:"%~dp0macro_d3d11_v3.dll" %libs% || exit /b 1
