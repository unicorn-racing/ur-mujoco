<#
Installs both simulators of this repository on Windows, without WSL. Double-click install_windows.bat, or in PowerShell:

    powershell -ExecutionPolicy Bypass -File install_windows.ps1 [-Ros] [-Cpu] [-Yes] [-Venv FOLDER]

    -Ros   also ROS 2 (Docker Desktop and a container image)
    -Cpu   do not use the NVIDIA card
    -Yes   ask nothing: install what is missing (without -Ros: no ROS 2)
    -Venv  folder of the Python environment (default: .venv in this folder)

It looks at the computer first, asks all questions at the start and can be run again at any time: what is there is kept.
#>
param([switch]$Ros, [switch]$Cpu, [switch]$Yes, [string]$Venv = "")
$ErrorActionPreference = "Stop"
$env:PYTHONWARNINGS = "ignore"          # pip prints long notes for package authors, not for users
$CudaTag = "cu134"          # the PyTorch build for NVIDIA. It must fit the versions in srx8/requirements.txt
$MinDriver = 580            # oldest NVIDIA driver for CUDA 13
$MinCompute = 7.5           # CUDA 13 supports RTX 20 / GTX 16 and newer
$Root = $PSScriptRoot
$Srx = Join-Path $Root "srx8"
if (-not $Venv) { $Venv = Join-Path $Root ".venv" }
$Venv = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Venv)
$Py = Join-Path $Venv "Scripts\python.exe"

function Write-Title($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Write-Note($text) { Write-Host "   $text" -ForegroundColor Yellow }
function Confirm-Step($text, [bool]$default = $true) {
    if ($Yes) { return $default }
    $answer = Read-Host "$text $(if ($default) { '[Y/n]' } else { '[y/N]' })"
    if (-not $answer) { return $default }
    return $answer -match '^\s*y'
}
function Invoke-Native($what, [scriptblock]$command) {
    & $command
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE). The lines above say why. After fixing it, run this script again." }
}
function Find-Python {
    $places = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $found = cmd /c 'py -3.12 -c "import sys; print(sys.executable)" 2>nul'
        if ($LASTEXITCODE -eq 0 -and $found) { return "$found".Trim() }
    }
    return $places | Where-Object { Test-Path $_ } | Select-Object -First 1
}
function Test-Compiler {
    $where = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $where)) { return $false }
    return [bool](& $where -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
}
function Get-Nvidia {
    $smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
    if (-not $smi) { return $null }
    $lines = @(cmd /c "`"$smi`" --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>nul")      # no Select-Object -First here: it spoils $LASTEXITCODE
    if ($LASTEXITCODE -ne 0 -or -not $lines -or "$($lines[0])" -notmatch '^(.+), *(\d+)\.(\d+), *(\d+\.\d+)$') { return $null }
    $invariant = [Globalization.CultureInfo]::InvariantCulture
    return [pscustomobject]@{ Name = $Matches[1]; Driver = "$($Matches[2]).$($Matches[3])"; Major = [int]$Matches[2]; Compute = [double]::Parse($Matches[4], $invariant) }
}
function Test-Docker { cmd /c "docker info >nul 2>nul"; return $LASTEXITCODE -eq 0 }

try {
    # 1. look at the computer
    Write-Title "This computer"
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq "ARM64") { throw "This needs 64-bit Windows on an Intel or AMD processor." }
    $basePython = Find-Python
    $compiler = Test-Compiler
    $nvidia = Get-Nvidia
    $docker = [bool](Get-Command docker -ErrorAction SilentlyContinue)
    $cards = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Virtual|Basic' } | ForEach-Object { $_.Name }) -join ", "
    $useCuda = $false
    Write-Host "   Python 3.12:   $(if ($basePython) { $basePython } else { 'missing' })"
    Write-Host "   C++ compiler:  $(if ($compiler) { 'found' } else { 'missing' })"
    Write-Host "   Graphics:      $cards"
    if ($nvidia -and $Cpu) { Write-Note "NVIDIA card found, but -Cpu was given: calculating on the processor." }
    elseif ($nvidia -and $nvidia.Compute -lt $MinCompute) { Write-Note "$($nvidia.Name) is too old for CUDA 13 (needs RTX 20 / GTX 16 or newer): calculating on the processor." }
    elseif ($nvidia -and $nvidia.Major -lt $MinDriver) {
        Write-Note "The NVIDIA driver $($nvidia.Driver) is too old: $MinDriver or newer is needed."
        Write-Note "Best: stop here, update it (NVIDIA app, or nvidia.com/drivers) and run this again."
        if (-not (Confirm-Step "Go on without the NVIDIA card?" $false)) { throw "Stopped: update the NVIDIA driver, then run this script again (or use -Cpu)." }
    }
    elseif ($nvidia) { $useCuda = $true; Write-Host "   -> $($nvidia.Name), driver $($nvidia.Driver): physics, sensors and learning run on the GPU" -ForegroundColor Green }
    elseif ($cards -match 'NVIDIA' -and -not $Cpu) {
        Write-Note "There is an NVIDIA card, but its driver does not answer (nvidia-smi). Install the driver from nvidia.com/drivers and run this again."
        if (-not (Confirm-Step "Go on without the NVIDIA card?" $false)) { throw "Stopped: install the NVIDIA driver, then run this script again (or use -Cpu)." }
    }
    else { Write-Host "   -> no NVIDIA card: calculating on the processor, pictures on the graphics card. Fine for driving and testing; long training is slow." -ForegroundColor Green }
    if ($Root -match 'OneDrive') { Write-Note "This folder is synchronised by OneDrive. The installation has several GB: better move the repository, or use -Venv." }
    if ($Venv.Length -gt 100) { Write-Note "The path $Venv is long. Windows allows 260 characters and some packages need 150 of them: use a shorter folder or -Venv." }
    $free = [math]::Round((Get-PSDrive ($Venv.Substring(0, 1))).Free / 1GB)
    if ($free -lt 15) { Write-Note "Only $free GB free on drive $($Venv.Substring(0, 1)):. 15 GB are recommended." }

    # 2. all questions
    Write-Title "What will be installed"
    if (-not $Ros -and -not $Yes) { $Ros = Confirm-Step "Also ROS 2? It needs Docker Desktop and about 1.3 GB for the image." $false }
    if (-not $basePython) { Write-Host "   - Python 3.12" }
    if (-not $compiler) { Write-Host "   - Microsoft C++ Build Tools (several GB, Windows asks for permission)" }
    Write-Host "   - the Python packages in $Venv, PyTorch for $(if ($useCuda) { 'NVIDIA' } else { 'the processor' })"
    if ($Ros) { Write-Host "   - $(if ($docker) { '' } else { 'Docker Desktop and ' })the ROS 2 image" }
    if (-not (Confirm-Step "Start?")) { Write-Host "Nothing was changed."; exit 0 }
    if ((-not $basePython -or -not $compiler -or ($Ros -and -not $docker)) -and -not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is missing. Install 'App Installer' from the Microsoft Store, then run this script again."
    }

    # 3. programs
    if (-not $basePython) {
        Write-Title "Python 3.12"
        Invoke-Native "Installing Python" { winget install --id Python.Python.3.12 -e --scope user --accept-package-agreements --accept-source-agreements }
        $basePython = Find-Python
        if (-not $basePython) { throw "Python 3.12 was installed but not found. Open a new window and run this script again." }
    }
    if (-not $compiler) {
        Write-Title "Microsoft C++ Build Tools (takes several minutes)"
        winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
        if (-not (Test-Compiler)) { throw "The C++ compiler is still missing. If Windows asked for a restart, restart and run this script again." }
    }

    # 4. Python packages
    Write-Title "Python packages (a few minutes)"
    $version = if (Test-Path $Py) { cmd /c "`"$Py`" -c `"import sys, pip; print('%d.%d' % sys.version_info[:2])`" 2>nul" }
    if ($version -and $version -ne "3.12") { throw "$Venv is an environment of Python $version, but 3.12 is needed. Choose another folder with -Venv." }
    if (-not $version) {
        $clear = @()
        if (Test-Path (Join-Path $Venv "pyvenv.cfg")) {          # for example the installation was interrupted
            Write-Note "The Python environment $Venv is damaged."
            if (-not (Confirm-Step "Delete it and make a new one?" ($Venv -eq (Join-Path $Root ".venv")))) { throw "Stopped: delete $Venv or choose another folder with -Venv." }
            $clear = @("--clear")
        }
        Invoke-Native "Making the Python environment" { & $basePython -m venv @clear $Venv }
    }
    Invoke-Native "Updating pip" { & $Py -m pip install --quiet --upgrade pip }
    $torch = (Select-String -Path (Join-Path $Srx "requirements.txt") -Pattern '^torch==(\S+)').Matches[0].Groups[1].Value
    $tag = if ($useCuda) { $CudaTag } else { "cpu" }
    Write-Host "   PyTorch $torch+$tag"
    Invoke-Native "Installing PyTorch" { & $Py -m pip install "torch==$torch+$tag" --index-url "https://download.pytorch.org/whl/$tag" }
    Invoke-Native "Installing the packages" { & $Py -m pip install -r (Join-Path $Srx "requirements.txt") }
    Invoke-Native "Installing ur_mujoco" { & $Py -m pip install --quiet -e "$Root[test,viz,view]" }
    if ($useCuda) {
        & $Py -m pip install --quiet warp-optix==0.4.0
        if ($LASTEXITCODE -ne 0) { Write-Note "The faster OptiX camera could not be installed. Everything else works without it." }
    }

    foreach ($part in "hall", "car") {          # 3 MB from the GitHub release, for ur-mujoco view
        & $Py -m ur_mujoco.cli "fetch-$part"
        if ($LASTEXITCODE -ne 0) { Write-Note "The $part files could not be downloaded. Later: ur-mujoco fetch-$part" }
    }

    # 5. does it work?
    Write-Title "Check (the first start compiles, about a minute)"
    Push-Location $Srx
    try { Invoke-Native "The check (if packages are damaged: delete the folder $Venv first)" { & $Py check_install.py $(if ($useCuda) { "--cuda" }) } } finally { Pop-Location }

    # 6. ROS 2
    $rosReady = $false
    if ($Ros) {
        Write-Title "ROS 2"
        if (-not $docker) {
            Invoke-Native "Installing Docker Desktop" { winget install --id Docker.DockerDesktop -e --accept-package-agreements --accept-source-agreements }
            Write-Note "Docker Desktop is installed. Restart Windows if it asks, open Docker Desktop once and accept its terms,"
            Write-Note "wait for 'Engine running', then run this script again with -Ros."
        }
        else {
            if (-not (Test-Docker)) {
                $desktop = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
                if (Test-Path $desktop) { Write-Host "   starting Docker Desktop ..."; Start-Process $desktop }
                for ($i = 0; $i -lt 60 -and -not (Test-Docker); $i++) { Start-Sleep 2 }
            }
            if (Test-Docker) {
                Push-Location $Srx
                try { Invoke-Native "Making the ROS 2 image" { & $Py -m racing.ros.windows build } } finally { Pop-Location }
                $rosReady = $true
            }
            else { Write-Note "Docker Desktop does not answer. Open it, wait for 'Engine running', then run this script again with -Ros." }
        }
    }

    # 7. what now
    Write-Title "Done. In PowerShell:"
    Write-Host "   & `"$Venv\Scripts\Activate.ps1`"; cd `"$Srx`"" -ForegroundColor Green
    Write-Host "   python -m racing.viewer.drive assets          # drive in the browser (srx8)"
    Write-Host "   ur-mujoco view                                # the other simulator, flat hall"
    if ($rosReady) { Write-Host "   python -m racing.ros.windows demo assets      # one lap through ROS 2" }
    if (-not $Yes -and (Confirm-Step "`nOpen the simulator now? (Ctrl+C ends it)")) {
        Push-Location $Srx
        try { & $Py -m racing.viewer.drive assets } finally { Pop-Location }
    }
}
catch {
    Write-Host "`n$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
