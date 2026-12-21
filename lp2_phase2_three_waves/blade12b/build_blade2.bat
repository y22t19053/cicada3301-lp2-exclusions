@echo off
cl /nologo /utf-8 /O2 /arch:AVX2 /std:c++17 /EHsc ^
  /I "%~dp0" "%~dp0blade2_fint_solver.cpp" /Fe:"%~dp0blade2_fint_solver.exe"
if errorlevel 1 exit /b 1
cl /nologo /utf-8 /O2 /arch:AVX2 /std:c++17 /EHsc ^
  /I "%~dp0" "%~dp0blade2_vdelete_solver.cpp" /Fe:"%~dp0blade2_vdelete_solver.exe"
