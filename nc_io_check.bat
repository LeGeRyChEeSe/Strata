@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d D:\Documents\Programmation\Projets\Strata
cl /nologo /std:c++20 /O2 /EHsc /I engine\include /I engine\src\nemochonk tools\nc_io_check.cpp /Fe:build-nemochonk\nc_io_check.exe /Fo:build-nemochonk\ > logs-nc-io-check-build.log 2>&1
if errorlevel 1 (echo CL_FAIL & type logs-nc-io-check-build.log & exit /b 1)
build-nemochonk\nc_io_check.exe "E:\LLM\models\ggml-org_nemochonk\NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
