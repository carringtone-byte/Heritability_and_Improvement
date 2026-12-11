$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$d=Join-Path $PSScriptRoot 'transformer_runs'
$lock1=$null; $lock2=$null
try {
  $lock1=[IO.File]::Open((Join-Path $d 'transformer_runner.lock'),'OpenOrCreate','ReadWrite','None')
  $lock2=[IO.File]::Open((Join-Path $d 'p31_sentence_decoder_runner.lock'),'OpenOrCreate','ReadWrite','None')
  & 'C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe' -B transformer_p31_sentence_decoder.py train
  exit $LASTEXITCODE
} finally {
  if($lock2){$lock2.Dispose()}
  if($lock1){$lock1.Dispose()}
}

