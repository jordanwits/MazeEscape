@echo off
rem Builds kit.dll with the Visual Studio 2019 Build Tools.
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 /LD kit.cpp /Fe:kit.dll
