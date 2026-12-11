$ErrorActionPreference='Stop'
$deadline=[DateTime]::UtcNow.AddMinutes(70)
do {
  $count=@(Get-ChildItem transformer_runs/transformer_full_interp/decoder/channel_forks -Filter *.pt -ErrorAction SilentlyContinue).Count
  if($count -eq 50){
    try { $f=[IO.File]::Open((Resolve-Path 'transformer_runs/transformer_runner.lock'),'Open','ReadWrite','None'); break }
    catch [IO.IOException] {}
  }
  if([DateTime]::UtcNow -ge $deadline){throw 'Channel forks not ready'}
  Start-Sleep -Seconds 20
} while ($true)
try { & 'C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe' -u -B transformer_full_interp_decoder_phase_lineage.py; $code=$LASTEXITCODE } finally { $f.Dispose() }
exit $code
