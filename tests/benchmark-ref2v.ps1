# PowerShell 7; requires a local Pika Ref2VA model set + FFmpeg. No downloads.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $ModelRoot,
    [string] $Reference = (Join-Path $PSScriptRoot '..\app.png'),
    [string] $Exe = (Join-Path $PSScriptRoot '..\dist\iw.exe'),
    [string] $OutputDir = [IO.Path]::GetTempPath(),
    [double] $Vram = 0,
    [int] $Frames = 124,
    [int] $Steps = 6,
    [int] $Seed = 42,
    [switch] $Sage,
    [switch] $Warm
)

$ErrorActionPreference = 'Stop'
$exePath = (Resolve-Path -LiteralPath $Exe).Path
$rootPath = (Resolve-Path -LiteralPath $ModelRoot).Path
$image = (Resolve-Path -LiteralPath $Reference).Path
$folder = Join-Path $OutputDir ("iw-ref2va-" + [guid]::NewGuid().ToString('N').Substring(0, 12))
$null = [IO.Directory]::CreateDirectory($folder)
$folder = (Resolve-Path -LiteralPath $folder).Path
$invariant = [Globalization.CultureInfo]::InvariantCulture
$count = if ($Warm) { 2 } else { 1 }
$argv = @('--root', $rootPath, 'generate', '-m', 'pika_h3_flex_ref2va',
    '-p', 'The colorful logo slowly turns in a softly lit studio.', '-i', $image,
    '--width', '1344', '--height', '768', '--frames', "$Frames", '--steps', "$Steps",
    '--seed', "$Seed", '--vram', $Vram.ToString($invariant), '--tile', '--count', "$count",
    '--output-dir', $folder)
if ($Sage) { $argv += '--sage' }
$log = [IO.StreamWriter]::new((Join-Path $folder 'timing.log'))
$clock = [Diagnostics.Stopwatch]::StartNew()
$stepsAt = @{}
$rows = [Collections.Generic.List[object]]::new()
Write-Host "Rendering in $folder. Avoid other GPU jobs during comparisons."
$oldHome = [Environment]::GetEnvironmentVariable('IMAGEWORKER_HOME', 'Process')
try {
    # Native stderr is progress, not a PowerShell failure.
    $ErrorActionPreference = 'Continue'
    # The CLI normally inherits settings.json next to the executable. Use an
    # empty home so a saved Sage/LoRA/preset does not change one side of an A/B.
    $env:IMAGEWORKER_HOME = $folder
    & $exePath @argv 2>&1 | ForEach-Object {
        $now = $clock.Elapsed.TotalSeconds
        $line = $_.ToString().Trim()
        $log.WriteLine(('{0:F3} {1}' -f $now, $line))
        if ($line -match '^sampling (\d+) (\d+)$') {
            $n = [int]$Matches[1]
            $stepsAt[$n] = $now
            if ($n -gt 0) { Write-Host "$line ($([math]::Round($now,1)) s)" }
        } elseif ($line.StartsWith('{')) {
            $result = $line | ConvertFrom-Json -ErrorAction Stop
            if ($null -ne $result.seconds -and $result.path) {
                $steady = $null
                if ($Steps -gt 1 -and $stepsAt.ContainsKey(1) -and $stepsAt.ContainsKey($Steps)) {
                    $steady = [math]::Round(($stepsAt[$Steps] - $stepsAt[1]) / ($Steps - 1), 3)
                }
                $rows.Add([pscustomobject]@{
                    warm = $result.warm; seed = $result.seed; seconds = $result.seconds
                    seconds_per_step_after_first = $steady; width = $result.width; height = $result.height
                    frames = $result.frames; fps = $result.fps; audio = $result.audio; path = $result.path
                })
                $stepsAt = @{}
            }
        }
    }
    $code = $LASTEXITCODE
    $clock.Stop()
} finally {
    $ErrorActionPreference = 'Stop'
    $log.Dispose()
    [Environment]::SetEnvironmentVariable('IMAGEWORKER_HOME', $oldHome, 'Process')
}
if ($code -ne 0 -or $rows.Count -ne $count) { throw "Render failed; see $folder\timing.log" }
foreach ($r in $rows) {
    if (!(Test-Path -LiteralPath $r.path -PathType Leaf)) { throw "Missing output $($r.path)" }
    $r | Add-Member -NotePropertyName sha256 -NotePropertyValue (Get-FileHash -Algorithm SHA256 -LiteralPath $r.path).Hash
}
$summary = [pscustomobject]@{
    exe = $exePath; model_root = $rootPath; reference = $image; vram = $Vram; sage = [bool] $Sage
    wall_seconds = [math]::Round($clock.Elapsed.TotalSeconds,3); results = $rows
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $folder 'summary.json') -Encoding utf8
$rows | Format-Table warm,seed,seconds,seconds_per_step_after_first,frames,fps,audio
Write-Host "Report and output: $folder"
