$ErrorActionPreference = 'Stop'
$work = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $work
$python = 'D:\河海研究生\大论文\第四章\代码\Chapter_four_scheduler\.venv-u1\Scripts\python.exe'
$target = Join-Path $work 'reports/P4_C04_FLEXHRCA_SEVEN_BP13_BP20_FAST_V1'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$receipt = Join-Path $target "$stamp.process.json"
$stdout = Join-Path $target "$stamp.stdout.log"
$stderr = Join-Path $target "$stamp.stderr.log"
$state = [ordered]@{started=(Get-Date).ToString('o'); wrapper_pid=$PID; python=$python; work=$work; stdout=$stdout; stderr=$stderr; status='starting';expected=96; expected_common=240}
function Write-RemainingStatus {
    $state.updated=(Get-Date).ToString('o')
    $state.records=@(Get-ChildItem "$target/cases" -File -Filter '*.json.gz' -Recurse -ErrorAction SilentlyContinue).Count
    $state | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
}
try {
    $env:PYTHONUTF8='1'
    if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -match '\-m flex_remaining\.run'}) {throw 'Already running'}
    Write-RemainingStatus
    $proc=Start-Process -FilePath $python -ArgumentList @('-B','-u','-m','flex_remaining.run') -WorkingDirectory $work -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $state.python_pid=$proc.Id
    $state.status='running'
    Write-RemainingStatus
    while (!$proc.WaitForExit(30000)) {Write-RemainingStatus}
    $proc.Refresh()
    $state.exit_code=$proc.ExitCode
    if ($proc.ExitCode -ne 0) {throw "Exit $($proc.ExitCode). See $stderr"}
    $v=Get-Content "$target/VERIFIED.json" -Raw | ConvertFrom-Json
    if ($v.legal -ne 96 -or $v.common_records -ne 240 -or (Get-FileHash "$target/COMPLETED.json").Hash -ne $v.completion_sha256) {throw 'Completion check failed'}
    $state.status='verified'
    $state.finished=(Get-Date).ToString('o')
    Write-RemainingStatus
} catch {
    $state.status='failed'
    $state.error=$_.ToString()
    Write-RemainingStatus
    exit 1
}
