$ErrorActionPreference = 'Stop'
$toolkit = & "$PSScriptRoot/../cuda-toolkit.ps1"
$cuda = $toolkit.Root
$include = "$cuda/include"
$lib = "$cuda/lib/x64"
if (!(Test-Path "$include/cudnn.h") -or !(Test-Path "$lib/cudnn.lib")) {
    $base = Join-Path $env:ProgramFiles 'NVIDIA/CUDNN'
    $sdk = Get-ChildItem "$base/v9.*/lib/13.*/x64/cudnn.lib" -ErrorAction SilentlyContinue |
        Where-Object {
            $root = $_.Directory.Parent.Parent.Parent.FullName
            $version = $_.Directory.Parent.Name
            (Test-Path "$root/include/$version/cudnn.h") -and (Test-Path "$root/bin/$version/x64/cudnn64_9.dll")
        } | Sort-Object { [version]$_.Directory.Parent.Parent.Parent.Name.Substring(1) }, { [version]$_.Directory.Parent.Name } -Descending | Select-Object -First 1
    if (!$sdk) {
        Write-Warning 'Skipping iw-sr.dll: cuDNN 9 SDK for CUDA 13 not found.'
        return $false
    }
    $lib = $sdk.Directory.FullName
    $include = Join-Path $sdk.Directory.Parent.Parent.Parent.FullName "include/$($sdk.Directory.Parent.Name)"
}
Write-Host "Building iw-sr.dll with $cuda and $include"
& "$PSScriptRoot/build.cmd" $cuda $include $lib | Out-Host
if ($LASTEXITCODE) { throw 'CUDA 13 / cuDNN upscale, FILM and background removal build failed' }
return $true
