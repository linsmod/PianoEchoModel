param([string]$Script = "probe_exit.py", [string]$Arg = "engine", [int]$TimeoutSec = 300)

$dir = "h:\迅雷下载\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\py-asio-sse"
Set-Location $dir
$out = "probe_$Arg.out.log"
$err = "probe_$Arg.err.log"
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process python -ArgumentList '-u', $Script, $Arg -WorkingDirectory $dir -PassThru -WindowStyle Hidden `
     -RedirectStandardOutput $out -RedirectStandardError $err
$done = $p.WaitForExit($TimeoutSec * 1000)
$sw.Stop()
if ($done) {
    $p.WaitForExit()   # 带超时的重载不填充 ExitCode，需再调无参版本
    $code = [int]$p.ExitCode
    $hex = "0x{0:X8}" -f ([uint32]$code)
    $res = ("arg={0} exit={1} ({2}) elapsed={3:N1}s" -f $Arg, $code, $hex, $sw.Elapsed.TotalSeconds)
} else {
    Stop-Process -Id $p.Id -Force
    $res = "arg=$Arg TIMEOUT>{0}s (进程卡在退出阶段，已强杀)" -f $TimeoutSec
}
$res | Set-Content "probe_$Arg.result.txt" -Encoding utf8
