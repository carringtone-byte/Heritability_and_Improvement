param([ValidateSet("p61_dev","p61_dev_decay")][string]$Stage="p61_dev")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "transformer_runs"
$lock=[IO.File]::Open((Join-Path $root "transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
    & $py -B transformer_e1_scale.py $Stage
    if ($LASTEXITCODE) { throw "Mod-61 lineage development failed: $LASTEXITCODE" }
} finally {
    $lock.Dispose()
}
