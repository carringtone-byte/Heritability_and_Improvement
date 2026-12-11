param([int[]]$Moduli=@(61,127,251,499,997))
$ErrorActionPreference="Stop"
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
Set-Location $PSScriptRoot
$gate=Get-Content "results/competence_locked_ridge_summary.json" -Raw | ConvertFrom-Json | Where-Object modulus -eq 31
if(-not $gate.gate){throw "Mod-31 gate did not clear; no larger bank opened."}
function Run-Py([string[]]$parameters){
 & $py -B @parameters
 if($LASTEXITCODE -ne 0){throw "Failed: $parameters ($LASTEXITCODE)"}
}
foreach($p in $Moduli){
 Write-Output "$(Get-Date -Format o) start p=$p"
 Run-Py @("competence_bank.py","--mod","$p")
 if(!(Test-Path ("results/competence_locked_ridge_{0}_scores.json" -f $p))){
  Run-Py @("competence_updater.py","locked","--mod","$p")
 }
 if(!(Test-Path ("results/competence_verified_{0}.json" -f $p))){ Run-Py @("verify_competence.py","$p") }
 $done = @(31,61,127,251,499,997) | Where-Object { Test-Path ("results/competence_locked_ridge_{0}_scores.json" -f $_) }
 Run-Py (@("competence_analysis.py","locked","--mod") + @($done | ForEach-Object {"$_"}))
 Run-Py @("render_competence.py")
 Write-Output "$(Get-Date -Format o) complete p=$p"
}


