param([switch] $PrintRoot)
# Use one toolkit for the native engine, VSR and the upscale/FILM library.
$ErrorActionPreference = 'Stop'
$base = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA'
foreach ($dir in @($env:CUDA_PATH_V13_0, "$base/v13.0", $env:CUDA_PATH)) {
    if (!$dir -or !(Test-Path "$dir/bin/nvcc.exe") -or !(Test-Path "$dir/bin/x64/cublas64_13.dll")) { continue }
    if (& "$dir/bin/nvcc.exe" --version | Select-String 'release 13\.0,') {
        $root = (Resolve-Path -LiteralPath $dir).Path
        if ($PrintRoot) { return $root }
        return [pscustomobject]@{ Root = $root; Version = '13.0' }
    }
}
throw 'CUDA Toolkit 13.0 required for portable builds. Set CUDA_PATH_V13_0 to its root.'
