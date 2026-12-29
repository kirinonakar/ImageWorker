@echo off
setlocal
cd /d "%~dp0"
set "VS=C:\Program Files\Microsoft Visual Studio\18\Community"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
rem MSVC and NVCC host passes: UTF-8 and ignore unknown pragmas (e.g. GCC).
set "CL=%CL% /utf-8 /wd4068"
rem NVCC: unused variables in template specializations (177), UCRT INFINITY cast (221).
set "NVCC_PREPEND_FLAGS=--diag-suppress=177,221 %NVCC_PREPEND_FLAGS%"
set "IW_CUDA_VERSION="
if "%~1"=="" (
    for /f "tokens=1,* delims=|" %%A in ('powershell.exe -NoProfile -Command "$t = .\cuda-toolkit.ps1; $t.Version + [char]124 + $t.Root"') do (
        set "IW_CUDA_VERSION=%%A"
        set "CUDA_PATH=%%B"
    )
) else (
    set "CUDA_PATH=%~1"
    set "IW_CUDA_VERSION=%~2"
)
if not defined IW_CUDA_VERSION exit /b 1
set "IW_BUILD=native/cuda-%IW_CUDA_VERSION%"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -S native/sd -B "%IW_BUILD%" -G Ninja "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real ^
    -DCMAKE_PROJECT_ggml_INCLUDE_BEFORE="%~dp0build-ggml.cmake" -DCMAKE_ASM_COMPILER=ml64.exe ^
    -DSD_CUDA=ON -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=OFF -DSD_OPENSSL=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_CUDA_GRAPHS=ON || exit /b 1
rem Localized /showIncludes can leave Ninja unaware of edits to precompiled headers.
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $dir='%IW_BUILD%/CMakeFiles/stable-diffusion.dir'; $pch=Join-Path $dir 'cmake_pch.cxx.pch'; if (Test-Path $pch) { $stamp=(Get-Item $pch).LastWriteTimeUtc; if (Get-ChildItem native/sd/src -Recurse -File -Include *.h,*.hpp,*.inl | Where-Object { $_.LastWriteTimeUtc -gt $stamp } | Select-Object -First 1) { (Get-Item (Join-Path $dir 'cmake_pch.hxx')).LastWriteTimeUtc=[DateTime]::UtcNow } }" || exit /b 1
cmake --build "%IW_BUILD%" -j 10
