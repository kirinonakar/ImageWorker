param([switch]$RebuildNative)
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    New-Item -ItemType Directory -Force target/release | Out-Null
    $vsr='native/vsr'
    $vsrCommit='42866a0eea0ffb1e8fe1c36426fbf8af8f76eb72'
    if (!(Test-Path $vsr)) {
        git clone --no-checkout https://github.com/tummypics/kandinsky-vsr-2.0-cpp-engine $vsr
        if ($LASTEXITCODE) { throw "Failed to download Kandinsky VSR engine" }
        git -C $vsr checkout --detach $vsrCommit
        if ($LASTEXITCODE) { throw "Failed to select Kandinsky VSR revision" }
    }
    if ((git -C $vsr rev-parse HEAD) -ne $vsrCommit) { throw "Expected VSR revision $vsrCommit" }
    $patch=Join-Path $PSScriptRoot '../patch/vsr.patch'
    $worker='target/release/iw-vsr.exe'
    $toolkit = & .\cuda-toolkit.ps1
    $stamp='target/release/iw-vsr.cuda-version'
    $compileVsr=$RebuildNative -or !(Test-Path $worker) -or !(Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $toolkit.Version
    # An unpatched checkout is expected on the first build.
    $ErrorActionPreference='Continue'
    git -C $vsr apply --reverse --check $patch 2>$null
    $ErrorActionPreference='Stop'
    if ($LASTEXITCODE) {
        git -C $vsr apply $patch
        if ($LASTEXITCODE) { throw "Failed to apply VSR GGUF patch" }
        $compileVsr=$true
    }
    if ($compileVsr -or (Get-Item vsr/*.cu,vsr/*.inc,vsr/build.cmd,$patch | Where-Object LastWriteTimeUtc -gt (Get-Item $worker).LastWriteTimeUtc)) {
        & .\vsr\build.cmd $toolkit.Root
        if ($LASTEXITCODE) { throw "Kandinsky VSR CUDA build failed" }
        Set-Content $stamp $toolkit.Version -Encoding ascii
    }
} finally { Pop-Location }
