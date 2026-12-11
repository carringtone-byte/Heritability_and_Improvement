$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "transformer_runs"
$lock=[IO.File]::Open((Join-Path $root "transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe"
    & $py -B run_transformer_e1_p127_dev_half_indep.py
    if ($LASTEXITCODE) {throw "Mod-127 intervention pilot failed: $LASTEXITCODE"}
    & $py -B audit_transformer_e1_scale.py transformer_runs/e1_scale_p127_dev_half_indep
    if ($LASTEXITCODE) {throw "Mod-127 packet audit failed: $LASTEXITCODE"}
} finally {
    $lock.Dispose()
}



