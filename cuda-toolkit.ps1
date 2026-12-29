param([switch] $PrintRoot)
# Use one toolkit for the native engine, VSR and the upscale/FILM library.
$ErrorActionPreference = 'Stop'
$base = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA'
$installed = Get-ChildItem "$base/v13.*" -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^v13\.\d+$' } |
    Sort-Object { [version]$_.Name.Substring(1) } -Descending
foreach ($dir in @($env:CUDA_PATH) + @($installed.FullName)) {
    if (!$dir -or !(Test-Path "$dir/bin/nvcc.exe") -or !(Test-Path "$dir/bin/x64/cublas64_13.dll")) { continue }
    $release = & "$dir/bin/nvcc.exe" --version | Select-String 'release (13\.\d+),'
    if ($release) {
        if ($PrintRoot) { return (Resolve-Path -LiteralPath $dir).Path }
        return [pscustomobject]@{ Root = (Resolve-Path -LiteralPath $dir).Path; Version = $release.Matches[0].Groups[1].Value }
    }
}
throw 'CUDA Toolkit 13.x not found. Set CUDA_PATH to a CUDA 13 toolkit root.'
