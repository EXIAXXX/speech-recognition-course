param(
    [string]$BasePython = '',
    [string]$PypiIndex = 'https://pypi.org/simple',
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'

function Invoke-CheckedPython {
    param([string[]]$Arguments)
    & $projectPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python command failed: $($Arguments -join ' ')" }
}

if (-not (Test-Path -LiteralPath $projectPython)) {
    if (-not $BasePython) {
        throw 'Pass -BasePython with a Python 3.10/3.11 executable. Existing environments are not modified.'
    }
    & $BasePython -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,12), sys.version"
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.10 or 3.11 is required' }
    & $BasePython -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}
Invoke-CheckedPython -Arguments @('-m','pip','install','--upgrade','pip','setuptools','wheel','--index-url',$PypiIndex)
$torchIndex = if ($CpuOnly) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu121' }
$localTorch = Join-Path $projectRoot 'artifacts/setup/local_wheels/torch-2.4.1+cu121-cp310-cp310-win_amd64.whl'
$localAudio = Join-Path $projectRoot 'artifacts/setup/wheels/torchaudio-2.4.1+cu121-cp310-cp310-win_amd64.whl'
$pythonTag = & $projectPython -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')"
if (-not $CpuOnly -and $pythonTag -eq 'cp310' -and (Test-Path -LiteralPath $localTorch) -and (Test-Path -LiteralPath $localAudio)) {
    Invoke-CheckedPython -Arguments @('-m','pip','install','--no-deps',$localTorch,$localAudio)
} else {
    Invoke-CheckedPython -Arguments @('-m','pip','install','torch==2.4.1','torchaudio==2.4.1','--index-url',$torchIndex)
}
Invoke-CheckedPython -Arguments @('-m','pip','install','-e','.','--index-url',$PypiIndex)
Invoke-CheckedPython -Arguments @('-m','vqanon.cli','doctor')
if (-not $CpuOnly) {
    Invoke-CheckedPython -Arguments @('-c',"import torch; assert torch.cuda.is_available(), 'CUDA is not available'")
}
Write-Host 'Setup complete. Use .\.venv\Scripts\python.exe for all project commands.'
