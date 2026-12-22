# Optional end-to-end GPU test. Uses the installed Z-Image Turbo model and creates PNGs.
param([string]$Bin="dist", [switch]$Sage)
$ErrorActionPreference='Stop'
$exe=(Resolve-Path "$Bin\iw.exe").Path
$p=[Diagnostics.Process]::new()
$p.StartInfo.FileName=$exe
$p.StartInfo.Arguments='mcp'
$p.StartInfo.CreateNoWindow=$true
$p.StartInfo.UseShellExecute=$false
$p.StartInfo.RedirectStandardInput=$true
$p.StartInfo.RedirectStandardOutput=$true
$p.StartInfo.StandardInputEncoding=[Text.UTF8Encoding]::new($false)
$p.StartInfo.StandardOutputEncoding=[Text.UTF8Encoding]::new($false)
function Invoke-Rpc([int]$id,[string]$method,$params){
 $msg=@{jsonrpc='2.0';id=$id;method=$method;params=$params}|ConvertTo-Json -Compress -Depth 10
 $p.StandardInput.WriteLine($msg)
 $line=$p.StandardOutput.ReadLineAsync()
 if(!$line.Wait(300000)){throw 'MCP timeout'}
 $reply=$line.Result|ConvertFrom-Json
 if ($reply.id -ne $id -or $reply.error -or $reply.result.isError){throw $line.Result}
 $reply.result
}
function New-Sample([int]$id){
 $r=Invoke-Rpc $id 'tools/call' @{name='generate';arguments=@{
  model='z_image_turbo';prompt='A small red wooden lighthouse on a rocky island, turquoise sea, sunny sky, detailed travel poster'
  settings=@{steps=8;width=1024;height=1024;seed=(97+$id);sage=[bool]$Sage;format='png'}
 }}
 $r.content[0].text|ConvertFrom-Json
}
try{
 [void]$p.Start()
 $null=Invoke-Rpc 1 'initialize' @{protocolVersion='2025-06-18';capabilities=@{};clientInfo=@{name='local-test';version='1'}}
 $p.StandardInput.WriteLine('{"jsonrpc":"2.0","method":"notifications/initialized"}')
 $a=New-Sample 2
 $b=New-Sample 3
 $a,$b|ConvertTo-Json -Compress
 if($a.warm -or !$b.warm -or $a.pid -ne $b.pid -or !(Test-Path $b.path)){throw 'cache not reused'}
 $worker=Get-Process -Id $b.pid
 $timer=[Diagnostics.Stopwatch]::StartNew()
 if(!$worker.WaitForExit(70000) -or $timer.Elapsed.TotalSeconds -lt 59){throw "unexpected expiry $($timer.Elapsed)"}
 "worker exited after $($timer.Elapsed.TotalSeconds) seconds"
 $c=New-Sample 4
 if ($c.warm){throw 'worker was not reloaded'}
 $worker=Get-Process -Id $c.pid
 $null=Invoke-Rpc 5 'tools/call' @{name='release_memory';arguments=@{}}
 if(!$worker.WaitForExit(3000)){throw 'release failed'}
 'manual release OK'
} finally{
 if(!$p.HasExited){$p.StandardInput.Close();if(!$p.WaitForExit(3000)){$p.Kill($true)}}
 $p.Dispose()
}
