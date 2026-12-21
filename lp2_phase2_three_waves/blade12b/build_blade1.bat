@echo off
cl /nologo /utf-8 /O2 /arch:AVX2 /std:c++17 /EHsc ^
  /I "%~dp0" "%~dp0blade1_wfst_fusion.cpp" /Fe:"%~dp0blade1_wfst_fusion.exe"
