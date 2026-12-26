$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'Chapter_four_scheduler'
$python = 'D:\河海研究生\大论文\第四章\代码\Chapter_four_scheduler\.venv-u1\Scripts\python.exe'
$out = Join-Path $work 'reports\P4_C04_FLEXHRCA_NINE_V2_BP01_BP10'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$receiptPath = Join-Path $out ('scheduled_' + $stamp + '.json')
$stdout = Join-Path $out ('scheduled_' + $stamp + '.stdout.log')
$stderr = Join-Path $out ('scheduled_' + $stamp + '.stderr.log')
$arguments = @('-u','-m','case_benchmark','run','--execute','--out','reports/P4_C04_FLEXHRCA_NINE_V2_BP01_BP10','--cases') + (1..10 | ForEach-Object { 'BP{0:D2}' -f $_ })
$receipt = [ordered]@{ started_at=(Get-Date).ToString('o'); task='ChapterFour-FlexHRCA-Nine-BP01-BP10'; working_directory=$work; python=$python; arguments=$arguments; wrapper_pid=$PID; stdout=$stdout; stderr=$stderr; expected_records=150; status='starting' }
try {
    Set-Location -LiteralPath $work
    $proc = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $work -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $receipt.python_pid = $proc.Id
    $receipt.status = 'running'
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    while (-not $proc.WaitForExit(30000)) {
        [ordered]@{ timestamp=(Get-Date).ToString('o'); python_pid=$proc.Id; alive=$true; records=@(Get-ChildItem (Join-Path $out 'cases') -Filter '*.json.gz' -Recurse -File -ErrorAction SilentlyContinue).Count } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'heartbeat.json') -Encoding utf8
    }
    $proc.Refresh()
    $receipt.exit_code = $proc.ExitCode
    $receipt.finished_at = (Get-Date).ToString('o')
    $receipt.status = if ($proc.ExitCode -eq 0 -and (Test-Path (Join-Path $out 'COMPLETED.json'))) { 'completed' } else { 'stopped_or_failed' }
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    exit $proc.ExitCode
} catch {
    $receipt.status = 'launcher_failed'
    $receipt.error = $_.ToString()
    $receipt.finished_at = (Get-Date).ToString('o')
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    throw
}
