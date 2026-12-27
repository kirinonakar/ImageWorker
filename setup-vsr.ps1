# Run once for video super-resolution, with the same model root as ImageWorker.
param([Parameter(Mandatory)][string]$ModelRoot)
$ErrorActionPreference = 'Stop'
$ModelRoot = (Resolve-Path -LiteralPath $ModelRoot).Path
$base = 'https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF/resolve/5932d05392420b67c1dac144d74212c442f0079e'
$files = @{
    'vae/diffusion_pytorch_model.safetensors' = '76460024619d6be1618bea3d676b0164f597106f0a518cae306f71b66433266e'
    'latent_upscaler/diffusion_pytorch_model.safetensors' = 'ee43faf02cda418cf368a9c391e27f90045b440d16088ad0c3d1a04b763dcd91'
}
foreach ($name in $files.Keys) {
    $file = if ($name.StartsWith('vae/')) {
        Join-Path $ModelRoot 'vae/kandinsky6_vsr2_kvae_bf16.safetensors'
    } else {
        Join-Path $ModelRoot 'latent_upscale_models/kandinsky6_vsr2_latent_upscaler_x2_x4_bf16.safetensors'
    }
    if (Test-Path -LiteralPath $file) {
        if ($files[$name] -and (Get-FileHash -LiteralPath $file).Hash -ne $files[$name]) {
            throw "Unexpected contents in $file"
        }
        continue
    }
    curl.exe -fSL --retry 3 --create-dirs -o "$file.part" "$base/$name"
    if ($LASTEXITCODE) { throw "Download failed for $name" }
    if ($files[$name] -and (Get-FileHash -LiteralPath "$file.part").Hash -ne $files[$name]) {
        throw "SHA256 mismatch for $name"
    }
    Move-Item -LiteralPath "$file.part" -Destination $file
}
