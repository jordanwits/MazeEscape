@echo off
rem Builds cloth.dll: kit.cpp with one change, the self-contact search shares its work in fixed portions. With that, a drape on N threads gives the same cloth every time.
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
powershell -NoProfile -Command "(Get-Content kit.cpp -Raw).Replace('schedule(dynamic, 512)', 'schedule(static)') | Set-Content -Encoding ascii cloth_tmp.cpp"
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 /LD cloth_tmp.cpp /Fe:cloth.dll
del cloth_tmp.cpp cloth_tmp.obj cloth.exp cloth.lib
