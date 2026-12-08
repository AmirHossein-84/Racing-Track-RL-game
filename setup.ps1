param([switch]$Cpu,[switch]$Cuda,[switch]$Smoke,[switch]$NoInstall)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-Checked([string]$Exe,[string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with code $LASTEXITCODE" }
}
function Find-Python {
    $ErrorActionPreference = 'Continue'
    $candidates = @()
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        foreach ($v in @('3.12','3.11','3.13')) {
            $p = & py.exe "-$v" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $candidates += ($p | Select-Object -Last 1) }
        }
    }
    foreach ($v in @('312','311','313')) {
        $candidates += "$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe"
        $candidates += "$env:ProgramFiles\Python$v\python.exe"
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { $candidates += $cmd.Source }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            & $candidate -c "import sys, struct; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        }
    }
    return $null
}
try {
    if ($Cpu -and $Cuda) { throw 'Choose only one of -Cpu or -Cuda.' }
    $venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venv)) {
        $python = Find-Python
        if (-not $python) {
            if ($NoInstall) { throw 'Python 3.11, 3.12 or 3.13 x64 is required.' }
            if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
                throw 'Install Python 3.12 x64 from https://www.python.org/downloads/windows/ then run start.bat again.'
            }
            Write-Host 'Installing Python 3.12 x64 using Windows Package Manager...'
            Invoke-Checked 'winget.exe' @('install','--id','Python.Python.3.12','--exact','--scope','user','--accept-package-agreements','--accept-source-agreements','--disable-interactivity')
            $python = Find-Python
            if (-not $python) { throw 'Python installed but not detected. Open a new PowerShell and run start.bat again.' }
        }
        Write-Host "Using $python"
        Invoke-Checked $python @('-m','venv','.venv')
    }
    $ErrorActionPreference = 'Continue'
    & $venv -c "import numpy, pygame, torch" 2>$null
    $needsDeps = $LASTEXITCODE -ne 0
    $ErrorActionPreference = 'Stop'
    if ($needsDeps -or $Cpu -or $Cuda) {
        if ($NoInstall) { throw 'Dependencies are missing.' }
        Invoke-Checked $venv @('-m','pip','install','--upgrade','pip')
        $gpu = $Cuda -or (-not $Cpu -and [bool](Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue))
        if ($gpu) {
            Write-Host 'Installing CUDA PyTorch (CUDA 12.6 wheel; current NVIDIA driver required)...'
            & $venv -m pip install --upgrade --force-reinstall 'torch==2.8.0' --index-url 'https://download.pytorch.org/whl/cu126'
            if ($LASTEXITCODE -ne 0) {
                if ($Cuda) { throw 'CUDA installation failed. Update your NVIDIA driver or run start.bat -Cpu.' }
                $gpu = $false
                Write-Warning 'CUDA wheel installation failed; falling back to CPU.'
            }
        }
        if (-not $gpu) {
            Invoke-Checked $venv @('-m','pip','install','--upgrade','--force-reinstall','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cpu')
        }
        Invoke-Checked $venv @('-m','pip','install','-r','requirements.txt')
    }
    Invoke-Checked $venv @('-c','import torch; print("PyTorch:",torch.__version__,"CUDA:",torch.cuda.is_available())')
    if ($Cuda) { Invoke-Checked $venv @('-c','import torch; assert torch.cuda.is_available(), "CUDA unavailable: update your NVIDIA driver"') }
    if ($Smoke) {
        $env:SDL_VIDEODRIVER='dummy'
        $env:SDL_AUDIODRIVER='dummy'
        Invoke-Checked $venv @('-m','racing.app','--frames','3')
    } else { Invoke-Checked $venv @('-m','racing.app') }
    exit 0
} catch {
    Write-Host $_ -ForegroundColor Red
    exit 1
}
