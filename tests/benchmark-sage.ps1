# PowerShell 7. Run one model at a time on an idle GPU.
param(
    [Parameter(Mandatory)][string]$ModelRoot,
    [string]$Exe = (Join-Path $PSScriptRoot '..\dist\iw.exe'),
    [string]$Model = 'qwen_image_2.1',
    [string]$Reference = (Join-Path $PSScriptRoot '..\app.png'),
    [ValidateRange(2,100)][int]$Steps = 7,
    [switch]$Flash
)
$ErrorActionPreference = 'Stop'
$dir = Join-Path ([IO.Path]::GetTempPath()) ("iw-sage-" + [guid]::NewGuid())
$null = New-Item -ItemType Directory -Path $dir
$argv = @('--root', $ModelRoot, 'generate', '-m', $Model, '-p', 'a blue vase on a table',
    '--negative', 'blurry, low quality, bad', '--width', '1024', '--height', '1536',
    '--steps', "$Steps", '--seed', '42', '-o', (Join-Path $dir 'result.png'))
if ($Reference) { $argv += @('--input', $Reference) }
if (!$Flash) { $argv += '--sage' }
$previousHome = $env:IMAGEWORKER_HOME
$previousTrace = $env:IMAGEWORKER_SAGE_TRACE
$at = @{}
$loads = 0
$fp4 = $false
$log = [IO.StreamWriter]::new((Join-Path $dir 'timing.log'))
try {
    $env:IMAGEWORKER_HOME = $dir
    $env:IMAGEWORKER_SAGE_TRACE = '1'
    $timer = [Diagnostics.Stopwatch]::StartNew()
    & $Exe @argv 2>&1 | ForEach-Object {
        $ms = $timer.ElapsedMilliseconds
        $line = $_.ToString().Trim()
        $log.WriteLine("$ms $line")
        if ($line -match '^sampling (\d+) \d+$') {
            $at[[int]$Matches[1]] = $ms
        } elseif ($line -match '^loading 0 [1-9]' -and $at.ContainsKey(1) -and !$at.ContainsKey($Steps)) {
            $loads++
        } elseif ($line.StartsWith('[Sage3 NVFP4]')) {
            $fp4 = $true
        }
    }
    if ($LASTEXITCODE -or !$at.ContainsKey(1) -or !$at.ContainsKey($Steps)) {
        throw "Incomplete run. See $dir\timing.log"
    }
} finally {
    $log.Dispose()
    $env:IMAGEWORKER_HOME = $previousHome
    $env:IMAGEWORKER_SAGE_TRACE = $previousTrace
}
[pscustomobject]@{
    Model = $Model
    NVFP4 = $fp4
    ReloadsAfterFirstStep = $loads
    MeanStepMsAfterFirst = [math]::Round(($at[$Steps] - $at[1]) / ($Steps - 1), 1)
    Folder = $dir
}
