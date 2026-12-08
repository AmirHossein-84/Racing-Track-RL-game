param(
    [switch]$Cpu,[switch]$Cuda,[switch]$Smoke,[switch]$NoInstall,
    [switch]$ListPython,[switch]$Benchmark,[switch]$Test,[switch]$Legacy,
    [ValidateRange(1,256)][int]$Agents=64,
    [ValidateRange(1,10000)][int]$Updates=40,
    [ValidateSet('oval','coastal','apex','switchback')][string]$Map='oval'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$probe=Join-Path $PSScriptRoot 'scripts\probe_python.py'
$runtime=@{'numpy'='numpy>=1.26,<3';'torch'='torch>=2.5,<3'}
if ($Legacy -or $Test) { $runtime['pygame-ce']='pygame-ce>=2.5,<3' }
function Invoke-Checked([string]$Exe,[string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with code $LASTEXITCODE" }
}
function Get-Probe([string]$Exe) {
    $ErrorActionPreference='Continue'
    try {
        $raw=@(& $Exe $probe 2>$null)
        if ($LASTEXITCODE -eq 0 -and $raw.Count) {
            return ($raw[-1] | ConvertFrom-Json)
        }
    } catch { }
    return $null
}
function Find-Pythons {
    $ErrorActionPreference='Continue'
    $paths=@()
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $lines=@(& py.exe -0p 2>$null)
        foreach ($line in $lines) {
            if ($line -match '(?i)((?:[a-z]:\\|\\\\)[^\r\n]*?python\.exe)\s*"?\s*$') { $paths += $Matches[1] }
        }
    }
    foreach ($cmd in @(Get-Command python.exe,python3.exe -All -ErrorAction SilentlyContinue)) {
        if ($cmd.Source -and $cmd.Source -notlike '*\Microsoft\WindowsApps\python*.exe') { $paths += $cmd.Source }
    }
    foreach ($root in @('HKCU:\Software\Python','HKLM:\Software\Python','HKLM:\Software\WOW6432Node\Python')) {
        foreach ($company in @(Get-ChildItem $root -ErrorAction SilentlyContinue)) {
            foreach ($tag in @(Get-ChildItem $company.PSPath -ErrorAction SilentlyContinue)) {
                $ip=Get-Item (Join-Path $tag.PSPath 'InstallPath') -ErrorAction SilentlyContinue
                if ($ip) {
                    $e=$ip.GetValue('ExecutablePath')
                    if ($e) { $paths += $e }
                    $d=$ip.GetValue('')
                    if ($d) { $paths += (Join-Path $d 'python.exe') }
                }
            }
        }
    }
    foreach ($root in @("$env:LOCALAPPDATA\Programs\Python",$env:ProgramFiles,($env:SystemDrive+'\'))) {
        if ($root -and (Test-Path -LiteralPath $root)) {
            foreach ($d in @(Get-ChildItem -LiteralPath $root -Directory -Filter 'Python*' -ErrorAction SilentlyContinue)) {
                $paths += (Join-Path $d.FullName 'python.exe')
            }
        }
    }
    foreach ($d in @(Get-ChildItem -LiteralPath $PSScriptRoot -Directory -Force -Filter '.venv*' -ErrorAction SilentlyContinue)) {
        $paths += (Join-Path $d.FullName 'Scripts\python.exe')
    }
    $seen=@{}; $seenExe=@{}; $results=@()
    foreach ($path in $paths) {
        if (-not $path -or -not (Test-Path -LiteralPath $path -PathType Leaf)) { continue }
        $full=(Get-Item -LiteralPath $path).FullName
        if ($seen.ContainsKey($full)) { continue }
        $seen[$full]=$true
        $q=Get-Probe $full
        if (-not $q) { Write-Host "Skipped (probe failed): $full"; continue }
        if ($seenExe.ContainsKey($q.exe)) { continue }
        $seenExe[$q.exe]=$true
        $local=$full.StartsWith($PSScriptRoot+'\.venv',[StringComparison]::OrdinalIgnoreCase)
        if ($q.venv -and -not $local) {
            $q.eligible=$false; $q.reason='External virtual environment; use its base Python instead'
        }
        $ready=0; $score=0
        if ($q.eligible) {
            foreach ($name in $runtime.Keys) {
                if ($q.packages.$name.ok) { $ready++; $score+=10 }
            }
            if ($q.packages.torch.ok) { $score+=100 }
            if ($Test -and $q.packages.pytest.ok) { $score+=2 }
            if ($Cuda -and $q.cuda) { $score+=10000 }
        }
        $q | Add-Member -NotePropertyName ready -NotePropertyValue $ready
        $q | Add-Member -NotePropertyName score -NotePropertyValue $score
        $q | Add-Member -NotePropertyName local -NotePropertyValue $local
        $results += $q
    }
    return $results
}
function Select-Python {
    $all=@(Find-Pythons)
    Write-Host 'Detected Python environments:'
    foreach ($q in $all) {
        if ($q.eligible) {
            $torch=$q.packages.torch.version
            $numpy=$q.packages.numpy.version
            $pygame=$q.packages.'pygame-ce'.version
            Write-Host ("  {0} | {1}/$($runtime.Count) ready | score {2} | torch={3} numpy={4} pygame-ce={5} CUDA={6} | {7}" -f $q.version,$q.ready,$q.score,$torch,$numpy,$pygame,$q.cuda,$q.exe,$runtime.Count)
            foreach ($name in $runtime.Keys) {
                if (-not $q.packages.$name.ok) { Write-Host "    $name : $($q.packages.$name.error)" }
            }
        } else { Write-Host "  $($q.version) | SKIP: $($q.reason) | $($q.exe)" }
    }
    $chosen=$all | Where-Object eligible | Sort-Object -Property @{Expression='score';Descending=$true},@{Expression='local';Descending=$true},@{Expression='minor';Descending=$true} | Select-Object -First 1
    if ($chosen) { Write-Host "Selected Python: $($chosen.exe) ($($chosen.version), $($chosen.ready)/$($runtime.Count) ready)" }
    return $chosen
}
function Get-ProjectEnv($chosen) {
    if ($chosen.local) { return $chosen.exe }
    $dir=Join-Path $PSScriptRoot '.venv'
    if (Test-Path -LiteralPath $dir) {
        $bytes=[Text.Encoding]::UTF8.GetBytes($chosen.exe.ToLowerInvariant())
        $sha=[Security.Cryptography.SHA256]::Create()
        try { $hash=([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-','').Substring(0,8) } finally { $sha.Dispose() }
        $dir=Join-Path $PSScriptRoot ('.venv-'+$chosen.minor+'-'+$hash)
    }
    $exe=Join-Path $dir 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $exe)) {
        Write-Host "Creating project environment with inherited packages: $dir"
        Invoke-Checked $chosen.exe @('-m','venv','--system-site-packages',$dir)
    }
    return $exe
}
function Install-Package([string]$Exe,[string]$Name,[string]$Spec,$Record,[string]$Index='',[bool]$Replace=$false) {
    if ($NoInstall) { throw "$Name needs installation or repair; remove -NoInstall." }
    $extra=@()
    if ($Index) { $extra=@('--index-url',$Index) }
    Write-Host "Installing/repairing only: $Name"
    if ($Replace -or $Record.version) {
        # Overlay an incompatible/broken inherited distribution locally; do not uninstall global packages.
        Invoke-Checked $Exe (@('-m','pip','install','--only-binary=:all:','--ignore-installed','--no-deps',$Spec)+$extra)
    }
    Invoke-Checked $Exe (@('-m','pip','install','--only-binary=:all:',$Spec)+$extra)
}
try {
    if ($Cpu -and $Cuda) { throw 'Choose only one of -Cpu or -Cuda.' }
    $selected=Select-Python
    if ($ListPython) { if ($selected) { exit 0 } else { exit 1 } }
    if (-not $selected) {
        if ($NoInstall) { throw 'Python 3.11-3.14 x64 is required.' }
        if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) { throw 'Install Python 3.12 x64 from https://www.python.org/downloads/windows/ and run again.' }
        Invoke-Checked 'winget.exe' @('install','--id','Python.Python.3.12','--exact','--scope','user','--accept-package-agreements','--accept-source-agreements','--disable-interactivity')
        $selected=Select-Python
        if (-not $selected) { throw 'Python installed but not detected; reopen PowerShell and run again.' }
    }
    $venv=Get-ProjectEnv $selected
    Write-Host "Project Python: $venv"
    $state=Get-Probe $venv
    if (-not $state -or -not $state.eligible) { throw 'Project environment is invalid.' }
    foreach ($name in @('numpy','pygame-ce') | Where-Object { $runtime.ContainsKey($_) }) {
        if (-not $state.packages.$name.ok) { Install-Package $venv $name $runtime[$name] $state.packages.$name }
    }
    $state=Get-Probe $venv
    if ($Cuda -and -not $state.cuda) {
        if ($state.packages.torch.ok -and $state.cuda_version) {
            throw "Existing CUDA PyTorch ($($state.cuda_version)) cannot run a CUDA tensor. Check your NVIDIA driver, or use -Cpu; avoiding a needless torch reinstall."
        }
        $spec='torch>=2.5,<3'
        Install-Package $venv 'torch (CUDA)' $spec $state.packages.torch 'https://download.pytorch.org/whl/cu126' $true
    } elseif (-not $state.packages.torch.ok) {
        Install-Package $venv 'torch (CPU)' $runtime.torch $state.packages.torch 'https://download.pytorch.org/whl/cpu'
    }
    $state=Get-Probe $venv
    foreach ($name in $runtime.Keys) {
        if (-not $state.packages.$name.ok) { throw "$name is not usable: $($state.packages.$name.error)" }
    }
    if ($Cuda -and -not $state.cuda) { throw 'CUDA test failed. Update your NVIDIA driver or run without -Cuda.' }
    $device='cpu'
    if ($Cuda) { $device='cuda' }
    $env:APEX_DEVICE=$device
    Write-Host "Runtime ready | device=$device | CUDA available=$($state.cuda) | no working packages were reinstalled."
    if ($Test) {
        if (-not $state.packages.pytest.ok) { Install-Package $venv 'pytest' 'pytest>=8,<10' $state.packages.pytest }
        $env:SDL_VIDEODRIVER='dummy'; $env:SDL_AUDIODRIVER='dummy'
        Invoke-Checked $venv @('-m','pytest','-q')
    } elseif ($Benchmark) {
        $layout='grand'; if ($Legacy) { $layout='legacy' }
        Invoke-Checked $venv @('-m','racing.benchmark','--device',$device,'--agents',"$Agents",'--updates',"$Updates",'--map',$Map,'--layout',$layout)
        Copy-Item -LiteralPath 'benchmark-result.json' -Destination ("benchmark-"+$device+".json") -Force
        Write-Host "Saved benchmark-$device.json"
    } elseif ($Legacy) {
        if ($Smoke) {
            $env:SDL_VIDEODRIVER='dummy'; $env:SDL_AUDIODRIVER='dummy'
            Invoke-Checked $venv @('-m','racing.app','--frames','3')
        } else { Invoke-Checked $venv @('-m','racing.app') }
    } elseif ($Smoke) { Invoke-Checked $venv @('-m','racing.web','--smoke') }
    else { Invoke-Checked $venv @('-m','racing.web') }
    exit 0
} catch {
    Write-Host $_ -ForegroundColor Red
    exit 1
}
