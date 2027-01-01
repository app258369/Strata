@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set PATH=%CUDA_PATH%\bin\x64;%PATH%

cmake -G Ninja -S engine/src/glimmer -B build/glimmer-cuda ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_BUILD_TESTS=ON ^
  -DGLIMMER_VERSION=0.1.100
if errorlevel 1 exit /b 1

cmake --build build/glimmer-cuda --target strata-glimmer glimmer_protocol_tests glimmer_unit_tests --parallel 2
if errorlevel 1 exit /b 1

build\glimmer-cuda\strata-glimmer.exe --version
if errorlevel 1 exit /b 1
build\glimmer-cuda\glimmer_protocol_tests.exe
if errorlevel 1 exit /b 1
build\glimmer-cuda\glimmer_unit_tests.exe --filter test_vision_
exit /b %errorlevel%
