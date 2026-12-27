# PowerShell 7. Uses one local CUDA worker and a fixed-seed text-to-image model.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ModelRoot,
    [string]$Exe = "$PSScriptRoot/../dist/iw.exe",
    [string]$Model = 'anima-turbo-v1.2.saf',
    [string]$Encoder = 'text_encoders/qwen3.5_9b_int8_convrot.safetensors',
    [string]$Kandinsky = 'diffusion_models/kandinsky_image_sr_2.0_fp8.safetensors',
    [string]$Vae = 'vae/ae.safetensors',
    [double]$Vram = 0,
    [switch]$CancelEnhance
)
$ErrorActionPreference = 'Stop'
$exePath = (Resolve-Path -LiteralPath $Exe).Path
$root = (Resolve-Path -LiteralPath $ModelRoot).Path
$folder = (New-Item -ItemType Directory "$PSScriptRoot/../target/retention-$([guid]::NewGuid())").FullName
function Get-ModelFile([string]$Path) {
    (Resolve-Path -LiteralPath (Join-Path $root $Path)).Path
}
$catalog = & $exePath --root $root models | ConvertFrom-Json
$matchesModel = @($catalog | Where-Object { $_.id.Contains($Model) })
if ($matchesModel.Count -ne 1) { throw "Expected one model matching $Model" }
$settings = & $exePath --root $root defaults $Model | ConvertFrom-Json
$settings.seed = 42
$settings.width = $settings.height = 512
$settings.steps = 4
$settings.vram = $Vram
$job = @{
    model = $matchesModel[0]; settings = $settings; adapters = @()
    prompt = 'A red lighthouse at the beach in sunshine'; negative = 'blurry'
}
$sr = @{ path = Get-ModelFile $Kandinsky; vae = Get-ModelFile $Vae; diffusion = $true; scale = 2 }
$text = @{
    llm_path = Get-ModelFile $Encoder
    tokenizer = (Join-Path (Split-Path $exePath) 'tokenizer_qwen3.5.json')
    vram = $Vram; prompt = $job.prompt; system = 'Describe the picture in one short sentence'
    max_tokens = 32; temperature = 0; top_k = 64; top_p = 0.95; min_p = 0.05
    repetition_penalty = 1; seed = 42
}
$start = [Diagnostics.ProcessStartInfo]::new($exePath, 'worker')
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardInput = $start.RedirectStandardOutput = $true
$start.StandardInputEncoding = [Text.UTF8Encoding]::new($false)
$start.StandardOutputEncoding = [Text.Encoding]::UTF8
$start.Environment['IMAGEWORKER_HOME'] = $folder
if ($env:CUDA_PATH) { $start.Environment['PATH'] = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH" }

function Invoke-WorkerRequest($Request, [switch]$Cancel) {
    $worker.StandardInput.WriteLine(($Request | ConvertTo-Json -Compress -Depth 12))
    if ($Cancel) {
        Start-Sleep -Milliseconds 150
        $worker.StandardInput.WriteLine('{"cancel":true}')
    }
    while ($null -ne ($line = $worker.StandardOutput.ReadLine())) {
        if ($line -notmatch '^@(text|result) (.+)$') { continue }
        $reply = $Matches[2] | ConvertFrom-Json
        if ($Cancel) {
            if (!$reply.cancelled) { throw "Expected cancellation, got $line" }
        } elseif ($reply.error) { throw $reply.error }
        return $reply
    }
    throw 'Worker closed before returning a result'
}
function Measure-Regeneration([string]$Stage, [string]$ExpectedHash) {
    $job.output = Join-Path $folder "$Stage.png"
    $reply = Invoke-WorkerRequest $job
    $hash = (Get-FileHash -LiteralPath $job.output).Hash
    if (($Stage -ne 'first' -and !$reply.warm) -or ($ExpectedHash -and $hash -ne $ExpectedHash)) {
        throw "Generation context or output changed after $Stage. See $folder"
    }
    Write-Host "$Stage  warm=$($reply.warm)  seconds=$($reply.seconds)"
    return $hash
}
$worker = [Diagnostics.Process]::Start($start)
try {
    $original = Measure-Regeneration first
    $null = Measure-Regeneration warm $original
    $enhanced = Invoke-WorkerRequest @{ text_generation = $text }
    if (!$enhanced.text) { throw 'Empty enhancement' }
    $null = Measure-Regeneration afterEnhance $original
    # A prompt-cache hit alone should not be needed to keep the generation model.
    $job.prompt = $enhanced.text
    $rewritten = Measure-Regeneration rewritten
    if ($rewritten -eq $original -and $job.prompt -ne $text.prompt) {
        throw 'Changed prompt produced the original image'
    }
    $job.prompt = $text.prompt
    if ($CancelEnhance) {
        $text.max_tokens = 320
        $null = Invoke-WorkerRequest @{ text_generation = $text } -Cancel
        $null = Measure-Regeneration afterCancel $original
    }
    $up = @{ input = "$folder/first.png"; output = "$folder/sr.png"; format = 'png'; upscale = $sr; vram = $Vram }
    $null = Invoke-WorkerRequest @{ upscale_job = $up }
    $null = Measure-Regeneration afterKandinsky $original
    $job.upscale = $sr
    $null = Measure-Regeneration inline (Get-FileHash -LiteralPath $up.output).Hash
    $job.Remove('upscale')
    $null = Measure-Regeneration afterInline $original
} finally {
    $worker.StandardInput.Close()
    if (!$worker.WaitForExit(10000)) { $worker.Kill() }
    $worker.Dispose()
}
