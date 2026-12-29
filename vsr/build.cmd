@echo off
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
set "CUDA_PATH=%~1"
if not defined CUDA_PATH for /f "delims=" %%T in ('powershell.exe -NoProfile -Command "(.\cuda-toolkit.ps1).Root"') do set "CUDA_PATH=%%T"
if not defined CUDA_PATH exit /b 1
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
nvcc -O3 -std=c++17 -arch=sm_120 --use_fast_math -Inative/vsr/src -Inative/vsr/third_party -Ivsr -Xcompiler "/wd4819 /wd4068 /openmp /arch:AVX2 /utf-8" --diag-suppress=177,221 vsr/worker.cu -o target/release/iw-vsr.exe -lcublas -lcublasLt
