$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'Chapter_four_scheduler'
$python = 'D:\河海研究生\大论文\第四章\代码\Chapter_four_scheduler\.venv-u1\Scripts\python.exe'
$old = Join-Path $work 'reports\P4_C04_FLEXHRCA_NINE_V2_BP01_BP10'
$out = Join-Path $work 'reports\P4_C04_FLEXHRCA_NINE_V3_BP01_BP09'
$last = Join-Path $old 'cases\F11-B\BP09\20268413.json.gz'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$receiptPath = Join-Path $out ('transition_' + $stamp + '.json')
$receipt = [ordered]@{status='waiting_for_BP09_second_seed'; started_at=(Get-Date).ToString('o'); wrapper_pid=$PID; expected_records=135; selected_cases='BP01--BP09'; old_task='ChapterFour-FlexHRCA-Nine-BP01-BP10'}
try {
    $receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
    $nextProcessCheck = Get-Date
    while (-not (Test-Path -LiteralPath $last)) {
        if ((Get-Date) -ge $nextProcessCheck) {
            $active = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -like '*case_benchmark run*P4_C04_FLEXHRCA_NINE_V2_BP01_BP10*' })
            if (-not $active.Count) { throw 'Old runner stopped before BP09 completed; preserve logs for inspection' }
            $nextProcessCheck = (Get-Date).AddSeconds(60)
        }
        Start-Sleep -Milliseconds 200
    }
    Stop-ScheduledTask -TaskName 'ChapterFour-FlexHRCA-Nine-BP01-BP10'
    Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -like '*case_benchmark run*P4_C04_FLEXHRCA_NINE_V2_BP01_BP10*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
    $receipt.status='validating_completed_BP09_and_switching'
    $receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
    Set-Location -LiteralPath $work
    & $python (Join-Path $PSScriptRoot 'prepare_bp09.py') *> (Join-Path $out ('transition_'+$stamp+'.validation.log'))
    if ($LASTEXITCODE -ne 0) { throw 'BP09 migration validation failed; no benchmark restarted' }
    $stdout=Join-Path $out ('scheduled_'+$stamp+'.stdout.log')
    $stderr=Join-Path $out ('scheduled_'+$stamp+'.stderr.log')
    $arguments=@('-u','-m','case_benchmark','run','--execute','--out','reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09','--cases') + (1..9 | ForEach-Object { 'BP{0:D2}' -f $_ })
    $proc=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $work -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $receipt.status='running_nine_cases'; $receipt.python_pid=$proc.Id; $receipt.stdout=$stdout; $receipt.stderr=$stderr
    $receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
    while (-not $proc.WaitForExit(30000)) {
        [ordered]@{timestamp=(Get-Date).ToString('o');python_pid=$proc.Id;alive=$true;records=@(Get-ChildItem (Join-Path $out 'cases') -Filter '*.json.gz' -Recurse -File -ErrorAction SilentlyContinue).Count} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'heartbeat.json') -Encoding utf8
    }
    $proc.Refresh(); $receipt.exit_code=$proc.ExitCode; $receipt.finished_at=(Get-Date).ToString('o')
    $receipt.status=if($proc.ExitCode -eq 0 -and (Test-Path (Join-Path $out 'COMPLETED.json'))){'completed'}else{'stopped_or_failed'}
    $receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
    exit $proc.ExitCode
} catch {
    $receipt.status='failed'; $receipt.error=$_.ToString(); $receipt.finished_at=(Get-Date).ToString('o')
    $receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
    throw
}
