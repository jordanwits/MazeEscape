@echo off
rem Builds robe.dll with the Visual Studio 2019 Build Tools.
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /std:c++17 /LD robe.cpp /Fe:robe.dll
del robe.obj robe.exp robe.lib 2>nul
