$ErrorActionPreference = 'Stop'
# Match build-native.cmd even when another toolkit owns the system CUDA_PATH.
$cuda = $env:CUDA_PATH_V13_0
if (!$cuda) { $cuda = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA/v13.0' }
if (!(Test-Path "$cuda/bin/nvcc.exe")) { throw "CUDA 13.0 toolkit missing: $cuda" }
$include = "$cuda/include"
$lib = "$cuda/lib/x64"
if (!(Test-Path "$include/cudnn.h") -or !(Test-Path "$lib/cudnn.lib")) {
    $base = Join-Path $env:ProgramFiles 'NVIDIA/CUDNN'
    $sdk = Get-ChildItem "$base/v*/lib/13.*/x64/cudnn.lib" -ErrorAction SilentlyContinue |
        Where-Object {
            $root = $_.Directory.Parent.Parent.Parent.FullName
            $version = $_.Directory.Parent.Name
            (Test-Path "$root/include/$version/cudnn.h") -and (Test-Path "$root/bin/$version/x64/cudnn64_9.dll")
        } | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$sdk) {
        Write-Warning 'Skipping iw-sr.dll: cuDNN 9 SDK for CUDA 13 not found.'
        return $false
    }
    $lib = $sdk.Directory.FullName
    $include = Join-Path $sdk.Directory.Parent.Parent.Parent.FullName "include/$($sdk.Directory.Parent.Name)"
}
Write-Host "Building iw-sr.dll with $cuda and $include"
& "$PSScriptRoot/build.cmd" $cuda $include $lib | Out-Host
if ($LASTEXITCODE) { throw 'CUDA 13 / cuDNN upscale and FILM build failed' }
return $true
