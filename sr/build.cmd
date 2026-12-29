@echo off
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
set "INC=/I native/sd/src /I native/sd/include /I native/sd/src/model_io /I native/sd/ggml/include /I native/sd/thirdparty /I native/vsr/third_party"
cl /nologo /O2 /MT /EHsc /std:c++17 /utf-8 /MP %INC% /c sr/pth.cpp native/sd/src/model_io/pickle_io.cpp /Fotarget\release\ || exit /b 1
cl /nologo /O2 /MT /utf-8 /c native/sd/thirdparty/zip.c /Fotarget/release/sr-zip.obj || exit /b 1
"%CUDA_PATH%\bin\nvcc.exe" -O3 -arch=sm_120 -shared -Xcompiler=/utf-8 -I native/vsr/third_party -I native/sd/thirdparty sr/video.cu sr/film.cu sr/transformer.cu ^
    target/release/pth.obj target/release/pickle_io.obj target/release/sr-zip.obj -lcudnn -lcublas -o target/release/iw-sr.dll --objdir-as-tempdir
