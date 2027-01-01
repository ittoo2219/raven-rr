# RAVEN RR preview - GPU check. Runs the two runners on this PC's GPU with automatic selection, writes text results to
# results\ and packs them into results_<date>.zip. No names of this PC, user or folders go in. The release and the model are
# in the results (the runners print them).
# The end (2027-01-01): one line per API (PASS, FAIL or NOT RUN, with the reason) and one RESULT line, also in summary.txt.
# Exit code: 0 = all that ran passed, and at least one API did; 1 = something failed; 2 = neither API could run here.
# RAVEN RR プレビュー - GPU の確かめ。この PC の GPU で 2 つの実行器を自動の選択で動かし、結果のテキストを zip にまとめます。
# 最後に、API ごとの合否と、全体の合否（RESULT）を 1 行ずつ出します。終了コード：0 合格、1 不合格、2 どちらも動かせない。
param([string]$Device = "auto")   # (for the developer's own test: a GPU by name, e.g. 5070; leave it for the check)
$ErrorActionPreference = "Continue"
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $kit
$res = Join-Path $kit "results"
$run = Join-Path $kit "running"   # what the programs write while they run; only the text without private names goes to results
foreach ($d in @($res, $run)) { if (Test-Path $d) { Remove-Item -Recurse -Force $d }; New-Item -ItemType Directory -Force $d | Out-Null }

function Hide-Private([string]$t) {
    # the kit's folder, the user and the PC name never leave this PC
    foreach ($p in @($kit, $kit.Replace('\', '/'), $kit.Replace('\', '\\'))) { if ($p) { $t = $t.Replace($p, "<kit>") } }
    foreach ($p in @($env:USERPROFILE, $env:USERNAME, $env:COMPUTERNAME)) { if ($p -and $p.Length -ge 3) { $t = $t.Replace($p, "<private>") } }
    return $t
}
function Read-Text([string]$f) {   # also while a program that does not end still has the file open
    if (-not (Test-Path $f)) { return "" }
    $r = New-Object IO.StreamReader([IO.File]::Open($f, "Open", "Read", "ReadWrite"))
    try { return $r.ReadToEnd() } finally { $r.Dispose() }
}
$summary = New-Object System.Collections.Generic.List[string]
# Runs one step. Returns "" when it is OK, else why not ($script:rc: its exit code, "timeout" or "not started"). OK (2027-01-01;
# before, any exit code 0): exit code 0, no "closed loop: FAIL" in its text and, for a loop, "closed loop: PASS"
function Run-Step([string]$name, [string]$exe, [string[]]$a, [int]$timeoutSec = 600) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    $out = Join-Path $res "$name.txt"
    $t0 = Get-Date
    $p = $null
    try {
        $p = Start-Process -FilePath (Join-Path $kit $exe) -ArgumentList $a -NoNewWindow -PassThru -WorkingDirectory $kit `
            -RedirectStandardOutput "$run\$name.o" -RedirectStandardError "$run\$name.e" -ErrorAction Stop
    } catch { }
    if (-not $p) { $rc = "not started" }   # (missing, or blocked by the antivirus)
    else {
        $null = $p.Handle   # (keeps the process handle, without which ExitCode stays empty after WaitForExit)
        # (a program that is stopped needs a moment to end: until then it holds its text and the GPU)
        if (-not $p.WaitForExit($timeoutSec * 1000)) { $p.Kill(); $null = $p.WaitForExit(20000); $rc = "timeout" } else { $rc = $p.ExitCode }
    }
    $script:rc = $rc
    $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $errTxt = Hide-Private (Read-Text "$run\$name.e")
    $txt = (Read-Text "$run\$name.o") + $errTxt
    $txt = Hide-Private ("args: " + ($a -join ' ') + "`r`n" + $txt + "`r`nexit: $rc, $sec s`r`n")
    [IO.File]::WriteAllText($out, $txt)
    $key = ($txt -split "`r?`n") | Where-Object { $_ -match '^RAVEN RR |^weights:|WARNING|device offers|D3D12 adapter|self-test|D3D12 device:|variant: auto|network: auto|^using:|^network:|closed loop: (PASS|FAIL) \(|worst O rel L1|^  total |^  network |^Error|ERROR|failed|lost|removed|cannot run|not supported' }
    $said = ($errTxt -split "`r?`n") | Where-Object { $_.Trim() } | Select-Object -First 1   # the runner's own reason
    $why = ""
    if ($rc -eq "not started") { $why = "$exe could not be started" }
    elseif ($rc -eq "timeout") { $why = "no end after $timeoutSec s" }
    elseif ($txt -cmatch 'closed loop: FAIL') { $why = "wrong picture: closed loop FAIL" }
    elseif ($rc -eq 3) { $why = "the GPU stopped (device lost)" }
    elseif ($rc -is [int] -and ($rc -lt 0 -or $rc -gt 255)) { $why = "the program crashed, exit code 0x{0:X8}" -f $rc }
    elseif ($rc -ne 0) { $why = if ($said) { $said.Trim() } else { "exit code $rc" } }
    elseif (($a -contains "--loop") -and $txt -cnotmatch 'closed loop: PASS') { $why = "the closed loop gave no result" }   # (-c: its heading says "closed loop: passes ..")
    if ($why.Length -gt 200) { $why = $why.Substring(0, 200) + "..." }
    $word = if ($rc -eq 1 -and $a -contains "--probe") { "NOT RUN" } else { "FAIL" }   # (the query's own answer, see Check-Api)
    $summary.Add("[$name] " + $(if ($why) { "${word}: $why" } else { "OK" }) + " (exit $rc, $sec s)")
    foreach ($l in $key) { $summary.Add("  " + $l.Trim()) }
    if ($why) { Write-Host "  ${word}: $why (exit $rc, $sec s)" -ForegroundColor $(if ($word -eq "FAIL") { "Red" } else { "Yellow" }) } else { Write-Host "  OK ($sec s)" -ForegroundColor Green }
    return $why
}

# One API: the query, 1 frame, 64 frames, the time. "NOT RUN (..)": the query ended by itself and says that it cannot run here
# (exit code 1); "FAIL (..)": a step failed, the query included (a crash, no end, not started; a wrong first frame ends the
# API's steps); "PASS": all are OK
function Check-Api([string[]]$names, [string]$exe, [string[]]$opt, [string[]]$scene) {
    $why = Run-Step $names[0] $exe (@("--probe") + $opt)
    if ($why -and $script:rc -eq 1) { return "NOT RUN ($why)" }
    if ($why) { return "FAIL (query: $why)" }
    $why = Run-Step $names[1] $exe (@("--loop", "--loop-frames", "1", "--allow-gpu") + $opt + $scene)
    if ($why) { return "FAIL (1 frame: $why)" }
    $bad = @()
    $why = Run-Step $names[2] $exe (@("--loop", "--loop-frames", "64", "--allow-gpu", "--json", "results\$($names[2]).json") + $opt + $scene)
    if ($why) { $bad += "64 frames: $why" }
    # the time: 40 sets of 25 frames (2 x sets + 4 of them run), fewer where a frame took long in the 64 frames, so that one set stays
    # below 0.5 s (Windows resets a GPU that is busy for 2 s) and the step below 2 minutes
    $sets = 40; $per = 25
    try { $sec = [double](ConvertFrom-Json (Read-Text "$res\$($names[2]).json")).loop.scenes[0].cpu_s_per_frame } catch { $sec = 0 }
    if ($sec -gt 0) {
        $per = [int][math]::Max(1, [math]::Min(25, [math]::Floor(0.5 / $sec)))
        $sets = [int][math]::Max(1, [math]::Min(40, [math]::Floor(60 / ($per * $sec)) - 2))
    }
    $why = Run-Step $names[3] $exe (@("--time", "$sets", "--time-per", "$per", "--time-scene", "810001", "--time-frame", "2", "--allow-gpu", "--json", "results\$($names[3]).json") + $opt)
    if ($why) { $bad += "time: $why" }
    if ($bad) { return "FAIL (" + ($bad -join "; ") + ")" }
    return "PASS"
}

Write-Host "RAVEN RR GPU check / GPU の確かめ"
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
$verdict = [ordered]@{}
# D3D12: the plain network (fp16 where the GPU has native 16-bit ops), root UAVs as in the Unity plugin
$verdict["D3D12"] = Check-Api @("01_d3d12_probe", "02_d3d12_1frame", "03_d3d12_64frames", "04_d3d12_time") "pass_run_d3d12.exe" `
    @("--device", $Device, "--variant", "auto", "--net", "auto", "--nn-alias", "--root-uav") $scene
# Vulkan: the matrix-unit network where the GPU offers it, else the plain network (on Vulkan with its own tiles for the
# small layers since 2026-12-16; the runner ignores the matrix-unit options then)
if ((Test-Path (Join-Path $env:SystemRoot "System32\vulkan-1.dll")) -or (Get-Command "vulkan-1.dll" -ErrorAction SilentlyContinue)) {
    $verdict["Vulkan"] = Check-Api @("05_vulkan_probe", "06_vulkan_1frame", "07_vulkan_64frames", "08_vulkan_time") "pass_run.exe" `
        @("--device", $Device, "--variant", "auto", "--net", "auto", "--nn-alias") $scene
} else { $verdict["Vulkan"] = "NOT RUN (no Vulkan driver on this PC: vulkan-1.dll is missing)" }

# the verdict
$nPass = @($verdict.Values | Where-Object { $_ -eq "PASS" }).Count
$nFail = @($verdict.Values | Where-Object { $_ -like "FAIL*" }).Count
$lines = @($verdict.Keys | ForEach-Object { "{0,-7} {1}" -f ($_ + ":"), $verdict[$_] })
if ($nFail) { $code = 1; $lines += "RESULT: FAIL - RAVEN RR does not work correctly on this PC with " + (@($verdict.Keys | Where-Object { $verdict[$_] -like "FAIL*" }) -join " and ") }
elseif ($nPass) { $code = 0; $lines += "RESULT: PASS - RAVEN RR works correctly on this PC (" + (@($verdict.Keys | Where-Object { $verdict[$_] -eq "PASS" }) -join " and ") + ")" }
else { $code = 2; $lines += "RESULT: NOT RUN - RAVEN RR could not be run on this PC" }
$summary.Add("")
foreach ($l in $lines) { $summary.Add($l) }

# the JSON files too: no private names
foreach ($f in Get-ChildItem $res -Filter *.json) { [IO.File]::WriteAllText($f.FullName, (Hide-Private ([IO.File]::ReadAllText($f.FullName)))) }
[IO.File]::WriteAllText((Join-Path $res "summary.txt"), ($summary -join "`r`n"))
Remove-Item -Recurse -Force $run -ErrorAction SilentlyContinue
$zip = Join-Path $kit ("results_" + (Get-Date -Format "yyyyMMdd_HHmm") + ".zip")
Compress-Archive -Path (Join-Path $res "*") -DestinationPath $zip -Force
Write-Host ""
Write-Host "----- summary -----"
$summary | Select-Object -First ($summary.Count - $lines.Count) | ForEach-Object { if ($_ -cmatch 'FAIL') { Write-Host $_ -ForegroundColor Red } else { Write-Host $_ } }
foreach ($l in $lines) { Write-Host $l -ForegroundColor $(if ($l -match '^[^(]*\bFAIL\b') { "Red" } elseif ($l -match '^[^(]*\bNOT RUN\b') { "Yellow" } else { "Green" }) }
Write-Host ""
if (Test-Path $zip) {
    Write-Host "Done: $(Split-Path -Leaf $zip)  Please attach it to an issue on the GitHub page where you got this kit, or send it back to whoever gave it to you." -ForegroundColor Green
    Write-Host "終わりました: $(Split-Path -Leaf $zip)  このキットを入手した GitHub のページの Issues に付けるか、渡した人に送り返してください（中身はテキストだけです。送る前に開いて読めます）" -ForegroundColor Green
} else {
    Write-Host "Done, but the zip could not be made. Please use the files in the folder results instead (text only)." -ForegroundColor Yellow
    Write-Host "終わりましたが、zip を作れませんでした。代わりに results フォルダの中のファイルを使ってください（中身はテキストだけです）" -ForegroundColor Yellow
}
exit $code
