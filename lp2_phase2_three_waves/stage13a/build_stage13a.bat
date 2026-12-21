@echo off
cl /nologo /utf-8 /O2 /arch:AVX2 /openmp /std:c++17 /EHsc ^
  /I "%~dp0..\blade12b" "%~dp0tierc_subseq_engine.cpp" /Fe:"%~dp0tierc_subseq_engine.exe"
if errorlevel 1 exit /b 1
cl /nologo /utf-8 /O2 /arch:AVX2 /openmp /std:c++17 /EHsc ^
  "%~dp0wave2b_spaceblind_wfst.cpp" /Fe:"%~dp0wave2b_spaceblind_wfst.exe"
