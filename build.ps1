param([switch]$RebuildNative,[switch]$Test)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$commit='400a53052b71177602590abfb33f8a39829d7d0a'
$sd='native/sd'
function Invoke-GitQuiet([string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & git @Arguments 2>$null | Out-Null
    return $LASTEXITCODE
}
if (Test-Path $sd) {
    if ((Invoke-GitQuiet @('-C', $sd, 'rev-parse', 'HEAD')) -or !(Test-Path "$sd/.git")) { throw "Unexpected native/sd directory; not overwriting it." }
}
# Preserve the previous checkout, including any local edits, and its CMake cache.
# The new checkout must not reuse a DLL or object files from the old engine.
if ((Test-Path "$sd/.git") -and (git -C $sd rev-parse HEAD) -eq 'b76a6c3a84194cfbfd3cc36c368a825c40129e48') {
    $suffix='-b76a6c3-' + [guid]::NewGuid().ToString('N').Substring(0,8)
    if (Test-Path native/cuda) { Rename-Item -LiteralPath native/cuda -NewName "cuda$suffix" }
    Rename-Item -LiteralPath $sd -NewName "sd$suffix"
}
if (!(Test-Path "$sd/.git")) {
    git clone --no-checkout --filter=blob:none https://github.com/leejet/stable-diffusion.cpp $sd
    if ($LASTEXITCODE) { throw "Failed to download stable-diffusion.cpp" }
    git -C $sd checkout --detach $commit
    if ($LASTEXITCODE) { throw "Failed to select the supported C ABI" }
}
if ((git -C $sd rev-parse HEAD) -ne $commit) {throw "Please use stable-diffusion.cpp $commit"}
# Check overlapping patches in an isolated index, leaving both the native
# working tree and the user's staging area untouched.
function Test-PatchUnderlay($base, $overlay, $next = $null) {
    if ((Invoke-GitQuiet @('-C',$sd,'apply','--reverse','--check',$overlay)) -ne 0) { return $false }
    $previous=$env:GIT_INDEX_FILE
    $tmp=Join-Path ([IO.Path]::GetTempPath()) ("iw-patch-index-" + [Guid]::NewGuid())
    try {
        $env:GIT_INDEX_FILE=$tmp
        if (Invoke-GitQuiet @('-C',$sd,'read-tree','HEAD')) { return $false }
        $layers = @($base, $overlay)
        if ($next) { $layers += $next }
        $paths = git -C $sd apply --numstat @layers | ForEach-Object { ($_ -split "`t",3)[2] } | Sort-Object -Unique
        if ($LASTEXITCODE -or !$paths) { return $false }
        if (Invoke-GitQuiet (@('-C',$sd,'add','--') + $paths)) { return $false }
        if (Invoke-GitQuiet @('-C',$sd,'apply','--cached','--reverse',$overlay)) { return $false }
        if ($next -and (Invoke-GitQuiet @('-C',$sd,'apply','--cached','--reverse',$next))) { return $false }
        return ((Invoke-GitQuiet @('-C',$sd,'apply','--cached','--reverse','--check',$base)) -eq 0)
    } finally {
        $env:GIT_INDEX_FILE=$previous
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
    }
}
$patchDir=Join-Path $PSScriptRoot 'patch'
$patched=$false
$fp8Patch=Join-Path $patchDir 'sage-fp8.patch'
foreach ($name in 'stable-diffusion.patch','kandinsky.patch','hires-cfg.patch','video-offload.patch','loader-progress.patch','sage-attention.patch','prompt-enhance.patch','film.patch','film-cut.patch','cuda-attention-layout.patch','wan-single-frame.patch','sampling-speed.patch','flux-qwen.patch','srvgg.patch','msvc-build.patch','sage-fp8.patch','vae.patch','rmbg3.patch','reference-resize.patch','gemma-enhance.patch','gemma-decode.patch') {
    $patch=Join-Path $patchDir $name
    if (!(Test-Path $patch)) { throw "Missing $patch" }
    if ((Invoke-GitQuiet @('-C', $sd, 'apply', '--reverse', '--check', $patch)) -ne 0) {
        if ($name -eq 'film.patch' -and (Test-PatchUnderlay $patch (Join-Path $patchDir 'film-cut.patch'))) { continue }
        $gemma=Join-Path $patchDir 'gemma-enhance.patch'
        if ($name -eq 'prompt-enhance.patch' -and (Test-PatchUnderlay $patch $gemma)) { continue }
        if ($name -eq 'stable-diffusion.patch' -and (Test-PatchUnderlay $patch $gemma (Join-Path $patchDir 'prompt-enhance.patch'))) { continue }
        if ($name -eq 'stable-diffusion.patch' -and (Test-PatchUnderlay $patch (Join-Path $patchDir 'prompt-enhance.patch'))) { continue }
        if ($name -eq 'sampling-speed.patch' -and (Test-PatchUnderlay $patch (Join-Path $patchDir 'flux-qwen.patch'))) { continue }
        if ($name -in 'sage-attention.patch','flux-qwen.patch','cuda-attention-layout.patch' -and (Test-PatchUnderlay $patch $fp8Patch)) { continue }
        if ($name -eq 'sampling-speed.patch' -and (Test-PatchUnderlay $patch $fp8Patch (Join-Path $patchDir 'flux-qwen.patch'))) { continue }
        git -C $sd apply $patch
        if ($LASTEXITCODE) { throw "Failed to apply $name" }
        $patched=$true
    }
}
$ggmlPatch=Join-Path $patchDir 'vae-ggml.patch'
if (!(Test-Path "$sd/ggml/.git")) {
    git -C $sd submodule update --init --depth 1 ggml
    if ($LASTEXITCODE) { throw "Failed to fetch ggml" }
}
if ((Invoke-GitQuiet @('-C', "$sd/ggml", 'apply', '--reverse', '--check', $ggmlPatch)) -ne 0) {
    git -C "$sd/ggml" apply $ggmlPatch
    if ($LASTEXITCODE) { throw "Failed to apply $ggmlPatch" }
    $patched=$true
}
$toolkit = & .\cuda-toolkit.ps1
$nativeBuild = "native/cuda-$($toolkit.Version)"
$stamp="$nativeBuild/imageworker-revision.txt"
if ((Test-Path $stamp) -and (Get-Item sr/scene_cut.h).LastWriteTimeUtc -gt (Get-Item $stamp).LastWriteTimeUtc) {
    (Get-Item "$sd/src/api/film.cpp").LastWriteTimeUtc=[DateTime]::UtcNow
    $patched=$true
}
if ($RebuildNative -or $patched -or !(Test-Path "$nativeBuild/bin/stable-diffusion.dll") -or
    !(Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $commit) {
    if (Test-Path $stamp) { Remove-Item -LiteralPath $stamp }
    git -C $sd submodule update --init --depth 1 ggml thirdparty/cutlass
    if ($LASTEXITCODE) { throw "Failed to fetch ggml / CUTLASS" }
    # Ninja may miss header dependencies in localized MSVC /showIncludes output.
    $pch="$nativeBuild/CMakeFiles/stable-diffusion.dir/cmake_pch.hxx"
    if (Test-Path $pch) { (Get-Item $pch).LastWriteTime=Get-Date }
    & .\build-native.cmd $toolkit.Root $toolkit.Version
    if ($LASTEXITCODE) { throw "CUDA build failed" }
    Set-Content -LiteralPath $stamp -Value $commit -Encoding ascii
}
New-Item -ItemType Directory -Force target/release | Out-Null
Copy-Item "$nativeBuild/bin/stable-diffusion.dll" target/release/
& .\vsr\build.ps1 -RebuildNative:$RebuildNative
$withSr = & .\sr\build.ps1
$tok='target/release/tokenizer_qwen3.5.json'
if (!(Test-Path $tok)) {
    curl.exe -fsSL --retry 2 -o $tok https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/resolve/main/tokenizer/tokenizer.json
    if ($LASTEXITCODE) {throw "Missing MOSS tokenizer"}
}
if ((Get-FileHash $tok).Hash -ne '06B9509352D2AF50381AB2247E083B80D32D5C0ABA91C272CA9FF729B6A0E523') { throw 'Unexpected MOSS tokenizer content' }
if ($Test) {
    cargo test --release --locked --features render-tests
    if ($LASTEXITCODE) {throw 'Test failure'}
}
# Build last to ensure the test renderer isn't linked into the shipping binaries.
cargo build --release --locked
if ($LASTEXITCODE) { throw "Rust build failed" }
New-Item -ItemType Directory -Force dist | Out-Null
New-Item -ItemType Directory -Force dist/skills/ImageWorker | Out-Null
Copy-Item skills/ImageWorker/SKILL.md dist/skills/ImageWorker/
Copy-Item target/release/ImageWorker.exe,target/release/iw.exe,target/release/stable-diffusion.dll,$tok,LICENSE,README.md dist/
# Clean up legacy background removal libraries on upgrades.
foreach ($file in 'onnxruntime.dll','onnxruntime_providers_shared.dll','onnxruntime_providers_cuda.dll','LICENSE-onnxruntime.txt','ThirdPartyNotices-onnxruntime.txt') {
    if (Test-Path -LiteralPath "dist/$file") { Remove-Item -LiteralPath "dist/$file" }
}
Copy-Item target/release/iw-vsr.exe dist/
if ($withSr) { Copy-Item target/release/iw-sr.dll dist/ }
Copy-Item native/vsr/third_party/nlohmann/LICENSE.MIT dist/LICENSE-json.txt
Copy-Item native/sd/LICENSE dist/LICENSE-sd.txt
Copy-Item native/sd/ggml/LICENSE dist/LICENSE-ggml.txt
Copy-Item native/sd/thirdparty/cutlass/LICENSE.txt dist/LICENSE-cutlass.txt
Copy-Item native/sd/thirdparty/oniguruma/COPYING dist/LICENSE-oniguruma.txt
Copy-Item native/sd/thirdparty/utf8proc/LICENSE.md dist/LICENSE-utf8proc.md
Copy-Item native/sd/thirdparty/LICENSE.darts_clone.txt dist/
Write-Output "Ready: $PSScriptRoot\dist\ImageWorker.exe"
