$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "transformer_runs"
$lock=[IO.File]::Open((Join-Path $root "transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
    & $py -B transformer_e1_scale.py p61_confirm
    if ($LASTEXITCODE) { throw "Mod-61 training failed: $LASTEXITCODE" }
    & $py -B audit_transformer_e1_scale.py transformer_runs/e1_scale_p61_confirm
    if ($LASTEXITCODE) { throw "Mod-61 packet audit failed: $LASTEXITCODE" }
    & $py -B audit_transformer_e1_scale.py transformer_runs/e1_scale_p61_confirm --device cuda --test
    if ($LASTEXITCODE) { throw "Mod-61 held-out scoring failed: $LASTEXITCODE" }
    & $py -B analyze_transformer_e1_scale.py transformer_runs/e1_scale_p61_confirm
    if ($LASTEXITCODE) { throw "Mod-61 analysis failed: $LASTEXITCODE" }
} finally {
    $lock.Dispose()
}

