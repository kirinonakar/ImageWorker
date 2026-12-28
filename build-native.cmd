@echo off
setlocal
cd /d "%~dp0"
set "VS=C:\Program Files\Microsoft Visual Studio\18\Community"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
rem MSVC and NVCC host passes: UTF-8 and ignore unknown pragmas (e.g. GCC).
set "CL=%CL% /utf-8 /wd4068"
rem NVCC: unused variables in template specializations (177), UCRT INFINITY cast (221).
set "NVCC_PREPEND_FLAGS=--diag-suppress=177,221 %NVCC_PREPEND_FLAGS%"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
set "PATH=%CUDA_PATH%\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -S native/sd -B native/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real ^
    -DCMAKE_PROJECT_ggml_INCLUDE_BEFORE="%~dp0build-ggml.cmake" -DCMAKE_ASM_COMPILER=ml64.exe ^
    -DSD_CUDA=ON -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=OFF -DSD_OPENSSL=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_CUDA_GRAPHS=ON || exit /b 1
rem Localized /showIncludes can leave Ninja unaware of edits to precompiled headers.
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $dir='native/cuda/CMakeFiles/stable-diffusion.dir'; $pch=Join-Path $dir 'cmake_pch.cxx.pch'; if (Test-Path $pch) { $stamp=(Get-Item $pch).LastWriteTimeUtc; if (Get-ChildItem native/sd/src -Recurse -File -Include *.h,*.hpp,*.inl | Where-Object { $_.LastWriteTimeUtc -gt $stamp } | Select-Object -First 1) { (Get-Item (Join-Path $dir 'cmake_pch.hxx')).LastWriteTimeUtc=[DateTime]::UtcNow } }" || exit /b 1
cmake --build native/cuda -j 10
