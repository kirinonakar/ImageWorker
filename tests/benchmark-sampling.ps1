# PowerShell 7. Run against two local iw.exe folders with their own native DLLs.
# Keep the seed fixed and change the prompt within a single worker to catch stale caches.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ModelRoot,
    [Parameter(Mandatory)][string]$BaselineExe,
    [string]$Exe = "$PSScriptRoot/../dist/iw.exe",
    [string]$Reference = "$PSScriptRoot/../app.png",
    [string[]]$Cases = @('anima','flux','ide','krea','z','moss','qwen','mini','ph3','video')
)
$ErrorActionPreference = 'Stop'
$names = @{
    anima = 'anima-turbo-v1.2.saf'
    flux = 'flux3-image'
    ide = 'ideogram_4.6'
    krea = 'krea2_turbo'
    z = 'z_image_turbo'
    moss = 'moss_image'
    qwen = 'qwen_image_2.1'
    mini = 'minimax_h3_image'
    ph3 = 'p_h3_image'
    video = 'minimax_h3_fl2va'
}
$root = (Resolve-Path -LiteralPath $ModelRoot).Path
$image = (Resolve-Path -LiteralPath $Reference).Path
$folder = Join-Path $PSScriptRoot "../target/sampling-$([guid]::NewGuid().ToString('N'))"
$previous = $env:IMAGEWORKER_HOME
try {
    foreach ($case in $Cases) {
        if (!$names.ContainsKey($case)) { throw "Unknown case $case" }
        $settings = @{ seed = 42; width = 1024; height = 1024 }
        $request = @{ model = $names[$case]; settings = $settings; negative = 'blurry, out of focus' }
        if ($case -in 'moss','qwen') {
            $settings.sampler = 'euler'
            $settings.scheduler = 'simple'
        }
        if ($case -in 'flux','ide','qwen','mini','ph3','video') { $request.input = $image }
        if ($case -eq 'video') {
            $settings.width = 768
            $settings.height = 448
            $settings.frames = 22
        }
        $first = 'A small red lighthouse on a rocky coastal cliff, ocean waves, golden sunlight, blue sky'
        $jobs = foreach ($prompt in $first,'A white sailboat under a starry night sky',$first) {
            $request.prompt = $prompt
            $request | ConvertTo-Json -Compress -Depth 5
        }
        $runs = foreach ($version in 'original','candidate') {
            $binary = if ($version -eq 'original') { $BaselineExe } else { $Exe }
            $env:IMAGEWORKER_HOME = (New-Item -ItemType Directory "$folder/$case-$version").FullName
            $log = Join-Path $env:IMAGEWORKER_HOME 'native.log'
            $rows = @($jobs | & $binary --root $root batch 2> $log | ConvertFrom-Json)
            if ($LASTEXITCODE -or $rows.Count -ne 3 -or $rows.Where({ $_.error }).Count) { throw "Generation failed. See $log" }
            $times = [regex]::Matches((Get-Content $log -Raw),'\bsample completed in ([.\d]+) (ms|s)\b')
            if ($times.Count -ne 3 -or ($rows.pid | Sort-Object -Unique).Count -ne 1) {
                throw "Expected three samples from one worker. See $log"
            }
            $warm = foreach ($t in $times[1,2]) {
                $value = [double]$t.Groups[1].Value
                if ($t.Groups[2].Value -eq 'ms') { $value / 1000 } else { $value }
            }
            $hash = foreach ($row in $rows) { (Get-FileHash -LiteralPath $row.path).Hash }
            if ($hash[0] -ne $hash[2] -or $hash[0] -eq $hash[1]) { throw "Prompt replay failed. See $log" }
            [pscustomobject]@{ Digests = $hash -join ','; Seconds = ($warm[0] + $warm[1]) / 2 }
        }
        if ($runs[0].Digests -ne $runs[1].Digests) { throw "Output mismatch for $case in $folder" }
        [pscustomobject]@{ Model = $case; Before = $runs[0].Seconds; After = $runs[1].Seconds }
    }
} finally {
    $env:IMAGEWORKER_HOME = $previous
}
