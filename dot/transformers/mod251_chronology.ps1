$ErrorActionPreference='Stop'
$root=$PSScriptRoot
Push-Location $root
try{
 $rows=@(
  @{part='Training bank';path='bank/competence/train_251.json'}
  @{part='Adaptation bank';path='bank/competence/adapt_251.json'}
  @{part='Held-out bank';path='bank/competence/test_251.json'}
  @{part='Locked updater states';path='results/competence_locked_ridge_251_state.json'}
  @{part='Locked scores';path='results/competence_locked_ridge_251_scores.json'}
  @{part='Replay verification';path='results/competence_verified_251.json'}
 )
 $source=(Get-Content results/scale.log | Select-String 'T.*(?:start|complete) p=251$' | ForEach-Object { $_.Line.Trim() })
 $out=@('# Mod 251: evidence chronology','','Times are UTC filesystem modification times for the current files, not independent attestations. Runner lines were written with the desktop timezone offset. The training and adaptation banks predate the resumed test. This record documents the split; it does not determine eligibility.','','| Stage | File | UTC | SHA-256 |','|---|---|---|---|')
 foreach($r in $rows){
  $f=Get-Item -LiteralPath $r.path
  $hash=(Get-FileHash -Algorithm SHA256 -LiteralPath $r.path).Hash.ToLowerInvariant()
  $out+=("| {0} | {1} | {2} | {3} |" -f $r.part,$r.path,$f.LastWriteTimeUtc.ToString('yyyy-MM-ddTHH:mm:ssZ'),$hash)
 }
 $out+=@('','## Run log markers','')+@($source | ForEach-Object {"- $_"})
 $out | Set-Content -LiteralPath 'results/RSI3_Mod251_Chronology.md' -Encoding UTF8
} finally { Pop-Location }

