# PowerShell 7. Run one model at a time on an idle GPU.
param(
    [Parameter(Mandatory)][string]$ModelRoot,
    [string]$Exe = (Join-Path $PSScriptRoot '..\dist\iw.exe'),
    [string]$Model = 'qwen_image_2.1',
    [string]$Reference = (Join-Path $PSScriptRoot '..\app.png'),
    [ValidateRange(2,100)][int]$Steps = 7,
    [int]$Width = 1024,
    [int]$Height = 1536,
    [int]$Frames = 1,
    [switch]$Flash,
    [switch]$FP4
)
$ErrorActionPreference = 'Stop'
if ($Flash -and $FP4) { throw 'Choose only one attention mode.' }
$dir = Join-Path ([IO.Path]::GetTempPath()) ("iw-sage-" + [guid]::NewGuid())
$null = New-Item -ItemType Directory -Path $dir
$argv = @('--root', $ModelRoot, 'generate', '-m', $Model, '-p', 'a blue vase on a table',
    '--negative', 'blurry, low quality, bad', '--width', "$Width", '--height', "$Height",
    '--steps', "$Steps", '--seed', '42', '--output-dir', $dir)
if ($Frames -gt 1) { $argv += @('--frames', "$Frames") }
if ($Reference) { $argv += @('--input', $Reference) }
if (!$Flash) { $argv += '--sage' }
$previousHome = $env:IMAGEWORKER_HOME
$previousTrace = $env:IMAGEWORKER_SAGE_TRACE
$previousFP4 = $env:IMAGEWORKER_SAGE_FP4
$at = @{}
$loads = 0
$kernels = @{}
$passes = @()
$conditioning = $null
$log = [IO.StreamWriter]::new((Join-Path $dir 'timing.log'))
try {
    $env:IMAGEWORKER_HOME = $dir
    $env:IMAGEWORKER_SAGE_TRACE = '1'
    $env:IMAGEWORKER_SAGE_FP4 = if ($FP4) { '1' } else { '0' }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    & $Exe @argv 2>&1 | ForEach-Object {
        $ms = $timer.ElapsedMilliseconds
        $line = $_.ToString().Trim()
        $log.WriteLine("$ms $line")
        if ($line -eq 'conditioning 0 0') {
            $conditioning = $ms
        } elseif ($line -match '^sampling (\d+) (\d+)$') {
            $step = [int]$Matches[1]
            $total = [int]$Matches[2]
            if ($step -eq 0) { $at = @{}; $loads = 0 }
            $at[$step] = $ms
            if ($step -eq $total -and $at.ContainsKey(1)) {
                $passes += [pscustomobject]@{
                    Pass = $passes.Count + 1
                    Steps = $total
                    FirstStepMs = if ($at.ContainsKey(0)) { $at[1] - $at[0] }
                    FromConditioningToFirstStepMs = if ($null -ne $conditioning) { $at[1] - $conditioning }
                    FromConditioningToPassEndMs = if ($null -ne $conditioning) { $ms - $conditioning }
                    ReloadsAfterFirstStep = $loads
                    MeanStepMsAfterFirst = if ($total -gt 1) {
                        [math]::Round(($ms - $at[1]) / ($total - 1), 1)
                    }
                }
            }
        } elseif ($line -match '^loading 0 [1-9]' -and $at.ContainsKey(1)) {
            $loads++
        } elseif ($line -match '^\[(Sage[^]]+)\] q=') {
            $kernels[$Matches[1]] = $true
        }
    }
    if ($LASTEXITCODE -or !$passes.Count) {
        throw "Incomplete run. See $dir\timing.log"
    }
} finally {
    $log.Dispose()
    $env:IMAGEWORKER_HOME = $previousHome
    $env:IMAGEWORKER_SAGE_TRACE = $previousTrace
    $env:IMAGEWORKER_SAGE_FP4 = $previousFP4
}
foreach ($pass in $passes) {
    $pass | Select-Object @{n='Model';e={$Model}}, @{n='SageKernels';e={$kernels.Keys -join ', '}}, *,
        @{n='Folder';e={$dir}}
}
