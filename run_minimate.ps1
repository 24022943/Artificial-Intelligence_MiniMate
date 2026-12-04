param(
    [int]$Port = 8765,
    [ValidateSet('piper', 'null')]
    [string]$Tts = 'piper',
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$Candidates = @(
    (Join-Path $Root '.venv\Scripts\python.exe'),
    (Join-Path $Root '.venv_voice\Scripts\python.exe'),
    (Join-Path (Split-Path -Parent $Root) 'minimate\.venv_voice\Scripts\python.exe')
)

$Python = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Python) {
    $Python = 'python'
}

$env:PYTHONPATH = Join-Path $Root 'src'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:USE_TF = '0'

$ArgsList = @('-m', 'minimate.monitor_server', '--root', $Root, '--port', "$Port", '--tts', $Tts)
if (-not $NoBrowser) {
    $ArgsList += '--open-browser'
}

Write-Host "MINIMATE Joint v3 (Zipformer + hf_joint_v3 + Piper)" -ForegroundColor Cyan
Write-Host "Python : $Python"
Write-Host "Root   : $Root"
Write-Host "URL    : http://127.0.0.1:$Port"
& $Python @ArgsList
