# Optional developer regression. Requires a built native/sd checkout, matching CUDA
# 12.8+ toolkit, MSVC x64 and an idle RTX 50-series GPU. No models or downloads.
[CmdletBinding()]
param(
    [string] $Cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0',
    [string] $VcVars = 'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat',
    [string] $Toolset = '14.44',
    [string] $Arch = 'sm_120a'
)
$ErrorActionPreference='Stop'
$source=(Resolve-Path (Join-Path $PSScriptRoot '..\native\sd')).Path
$include=Join-Path $source 'src\core\cuda'
$cu=(Resolve-Path (Join-Path $PSScriptRoot 'sage-fp4-check.cu')).Path
$nvcc=(Resolve-Path (Join-Path $Cuda 'bin\nvcc.exe')).Path
$vc=(Resolve-Path $VcVars).Path
$folder=Join-Path ([IO.Path]::GetTempPath()) ('iw-sage-' + [guid]::NewGuid().ToString('N'))
$original=Join-Path $folder 'original'
$null=[IO.Directory]::CreateDirectory($original)
Push-Location -LiteralPath $folder
try {
    foreach ($name in 'sage_kernels.cuh','sage_fp4.cuh') {
        $text = & git -C $source show ("HEAD:src/core/cuda/"+$name)
        if ($LASTEXITCODE) { throw "Missing pinned original $name" }
        [IO.File]::WriteAllLines((Join-Path $original $name),[string[]]$text,
            [Text.UTF8Encoding]::new($false))
    }
    @(
        '@echo off'
        ('call "{0}" -vcvars_ver={1} >nul || exit /b 1' -f $vc,$Toolset)
        'set "CL=%CL% /utf-8 /wd4068"'
        ('set "PATH={0}\bin;%PATH%"' -f $Cuda)
        ('"{0}" -std=c++17 -arch={1} -O3 --use_fast_math --diag-suppress=177,221 -DNDEBUG -I"%~1" -I"{2}" "{3}" -o "%~2.exe"' -f $nvcc,$Arch,$include,$cu)
    ) | Set-Content -LiteralPath compile.cmd -Encoding ascii
    foreach ($variant in 'original','patched') {
        $inc=if($variant -eq 'original'){$original}else{$include}
        & .\compile.cmd $inc $variant
        if($LASTEXITCODE){throw "Failed to compile $variant"}
    }
    # dim, query, key, query/kv heads, batch, fp16. Last shape exercises a
    # non-even tail when packing head groups, and the batched/odd GQA case
    # checks output strides without assuming square or contiguous inputs.
    $cases=@(
        @(64,257,275,8,8,1,1),
        @(85,657,375,6,2,2,0),
        @(128,4096,128,16,16,1,1),
        @(128,15119,15119,8,8,1,0),
        @(128,39777,39777,56,56,1,0),  # actual 1344x768/124-frame Pika long attention
        @(128,6101,23999,64,32,2,1)
    )
    foreach($shape in $cases) {
        foreach($variant in 'original','patched') {
            & ".\$variant.exe" @shape 5 "$variant.bin"
            if ($LASTEXITCODE) { throw "Failed $variant / $shape" }
        }
        if ((Get-FileHash -LiteralPath original.bin).Hash -ne (Get-FileHash -LiteralPath patched.bin).Hash) {
            throw "Output differed from pinned Sage3: $shape"
        }
        Remove-Item -LiteralPath original.bin,patched.bin
    }
    Write-Output 'All FP32 outputs are byte-identical to pinned Sage3.'
} finally {
    Pop-Location
    # This directory was created exclusively for this run. Never remove anything
    # outside the resolved system temp parent, including on an early exception.
    $actual=[IO.DirectoryInfo]::new([IO.Path]::GetFullPath($folder))
    $temp=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
    if($actual.Parent.FullName.TrimEnd('\') -eq $temp -and $actual.Name -match '^iw-sage-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $actual.FullName -Force -Recurse
    }
}

