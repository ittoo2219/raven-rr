# RAVEN RR 0.1.0 preview - GPU check (release preparation). Runs the two runners on this PC's GPU with automatic selection,
# writes text results to results\ and packs them into results_<date>.zip. No names of this PC, user or folders go in.
# RAVEN RR 0.1.0 プレビュー - GPU の確かめ。この PC の GPU で 2 つの実行器を自動の選択で動かし、結果のテキストを zip にまとめます。
param([string]$Device = "auto")   # (for the developer's own test: a GPU by name, e.g. 5070; leave it for the check)
$ErrorActionPreference = "Continue"
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $kit
$res = Join-Path $kit "results"
if (Test-Path $res) { Remove-Item -Recurse -Force $res }
New-Item -ItemType Directory $res | Out-Null

function Hide-Private([string]$t) {
    # the kit's folder, the user and the PC name never leave this PC
    foreach ($p in @($kit, $kit.Replace('\', '/'), $kit.Replace('\', '\\'))) { if ($p) { $t = $t.Replace($p, "<kit>") } }
    foreach ($p in @($env:USERPROFILE, $env:USERNAME, $env:COMPUTERNAME)) { if ($p -and $p.Length -ge 3) { $t = $t.Replace($p, "<private>") } }
    return $t
}
$summary = New-Object System.Collections.Generic.List[string]
function Run-Step([string]$name, [string]$exe, [string[]]$a, [int]$timeoutSec = 600) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    $out = Join-Path $res "$name.txt"
    $t0 = Get-Date
    $p = Start-Process -FilePath (Join-Path $kit $exe) -ArgumentList $a -NoNewWindow -PassThru -WorkingDirectory $kit `
        -RedirectStandardOutput "$out.o" -RedirectStandardError "$out.e"
    $null = $p.Handle   # (keeps the process handle, without which ExitCode stays empty after WaitForExit)
    if (-not $p.WaitForExit($timeoutSec * 1000)) { $p.Kill(); $rc = "timeout" } else { $rc = $p.ExitCode }
    $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $txt = ""
    if (Test-Path "$out.o") { $txt += [IO.File]::ReadAllText("$out.o") }
    if (Test-Path "$out.e") { $txt += [IO.File]::ReadAllText("$out.e") }
    Remove-Item "$out.o", "$out.e" -ErrorAction SilentlyContinue
    $txt = Hide-Private ("args: " + ($a -join ' ') + "`r`n" + $txt + "`r`nexit: $rc, $sec s`r`n")
    [IO.File]::WriteAllText($out, $txt)
    $key = ($txt -split "`r?`n") | Where-Object { $_ -match 'device offers|D3D12 adapter|self-test|D3D12 device:|variant: auto|network: auto|^using:|^network:|closed loop: (PASS|FAIL)|worst O rel L1|^  total |^  network |^Error|ERROR|failed|lost|removed' }
    $summary.Add("[$name] exit $rc, $sec s")
    foreach ($l in $key) { $summary.Add("  " + $l.Trim()) }
    if ($rc -eq 0) { Write-Host "  OK ($sec s)" -ForegroundColor Green } else { Write-Host "  exit $rc ($sec s) - continuing" -ForegroundColor Yellow }
    return $rc
}

Write-Host "RAVEN RR 0.1.0 GPU check / GPU の確かめ"
Write-Host "Please save your work and close games or heavy apps first. / 作業を保存し、ゲームなど重いアプリを閉じてから進めてください。"

# 0. this PC: Windows version and the GPUs (name, driver) - no PC or user name
$os = Get-CimInstance Win32_OperatingSystem
$sys = @("Windows: $($os.Caption) $($os.Version) (build $($os.BuildNumber))")
# real GPUs only (no virtual display adapters)
foreach ($g in Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -like 'PCI\*' }) { $sys += "GPU: $($g.Name), driver $($g.DriverVersion) ($($g.DriverDate))" }
$sys += "CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
[IO.File]::WriteAllText((Join-Path $res "00_system.txt"), (Hide-Private ($sys -join "`r`n")))
foreach ($l in $sys) { $summary.Add($l); Write-Host $l }

$scene = @("--scene", "810001")
# D3D12: the plain network (fp16 where the GPU has native 16-bit ops), root UAVs as in the Unity plugin
$d = @("--device", $Device, "--variant", "auto", "--net", "auto", "--nn-alias", "--root-uav")
Run-Step "01_d3d12_probe" "pass_run_d3d12.exe" (@("--probe") + $d) | Out-Null
$rc = Run-Step "02_d3d12_1frame" "pass_run_d3d12.exe" (@("--loop", "--loop-frames", "1", "--allow-gpu") + $d + $scene)
if ($rc -eq 0) {
    Run-Step "03_d3d12_64frames" "pass_run_d3d12.exe" (@("--loop", "--loop-frames", "64", "--allow-gpu", "--json", "results\03_d3d12_64frames.json") + $d + $scene) | Out-Null
    Run-Step "04_d3d12_time" "pass_run_d3d12.exe" (@("--time", "40", "--time-per", "25", "--time-scene", "810001", "--time-frame", "2", "--allow-gpu", "--json", "results\04_d3d12_time.json") + $d) | Out-Null
}
# Vulkan: the matrix-unit network where the GPU offers it, else the plain network (on Vulkan with its own tiles for the
# small layers since 2026-12-16; the runner ignores the matrix-unit options then)
$v = @("--device", $Device, "--variant", "auto", "--net", "auto", "--nn-tile-preset", "5070", "--nn-alias")
Run-Step "05_vulkan_probe" "pass_run.exe" (@("--probe") + $v) | Out-Null
$rc = Run-Step "06_vulkan_1frame" "pass_run.exe" (@("--loop", "--loop-frames", "1", "--allow-gpu") + $v + $scene)
if ($rc -eq 0) {
    Run-Step "07_vulkan_64frames" "pass_run.exe" (@("--loop", "--loop-frames", "64", "--allow-gpu", "--json", "results\07_vulkan_64frames.json") + $v + $scene) | Out-Null
    Run-Step "08_vulkan_time" "pass_run.exe" (@("--time", "40", "--time-per", "25", "--time-scene", "810001", "--time-frame", "2", "--allow-gpu", "--json", "results\08_vulkan_time.json") + $v) | Out-Null
}

# the JSON files too: no private names
foreach ($f in Get-ChildItem $res -Filter *.json) { [IO.File]::WriteAllText($f.FullName, (Hide-Private ([IO.File]::ReadAllText($f.FullName)))) }
[IO.File]::WriteAllText((Join-Path $res "summary.txt"), ($summary -join "`r`n"))
$zip = Join-Path $kit ("results_" + (Get-Date -Format "yyyyMMdd_HHmm") + ".zip")
Compress-Archive -Path (Join-Path $res "*") -DestinationPath $zip -Force
Write-Host ""
Write-Host "----- summary -----"
$summary | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Done. Please send back: $(Split-Path -Leaf $zip)" -ForegroundColor Green
Write-Host "終わりました。この zip を送り返してください: $(Split-Path -Leaf $zip)（中身はテキストだけです。送る前に開いて読めます）" -ForegroundColor Green
