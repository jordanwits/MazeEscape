@echo off
rem Builds ruffle_cloth.dll for ruffle.py: kit/kit.cpp with two changes. The self-contact search shares its work in fixed portions (as in kit/cloth.dll), and the last batch of contacts runs on one thread:
rem a point has room for 63 contacts that may be solved side by side, in the gathers of the collar some have more, and what is left over used to be solved by several threads at once, a little different every run.
rem With both, any number of threads gives the same cloth, the one that kit.dll gives on one thread.
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
powershell -NoProfile -Command "$s = (Get-Content kit\kit.cpp -Raw).Replace([string][char]13, '').Replace('schedule(dynamic, 512)', 'schedule(static)'); $i = $s.IndexOf('const double sd = P->self_dist'); $j = $s.IndexOf('schedule(static)', $i); if ($i -lt 0 -or $j -lt 0) { exit 1 }; $s.Substring(0, $j) + 'schedule(static) if(c < 63)' + $s.Substring($j + 16) | Set-Content -Encoding ascii ruffle_cloth_tmp.cpp"
if errorlevel 1 exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 /LD ruffle_cloth_tmp.cpp /Fe:ruffle_cloth.dll
del ruffle_cloth_tmp.cpp ruffle_cloth_tmp.obj ruffle_cloth.exp ruffle_cloth.lib
