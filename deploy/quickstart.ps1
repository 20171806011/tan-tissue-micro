<#
.SYNOPSIS
    One-command Windows PowerShell onboarding, verification, benchmark, and lab launcher
    for tan-tissue-micro.

.DESCRIPTION
    Resolves the repository root relative to this script, locates an active Python >= 3.11
    environment with tan_tissue installed (or creates/reuses .venv and installs editable),
    configures safe Numba/OpenMP environment variables, and runs verification, quick
    benchmarks, or the local web hub server.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --verify-only
    powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --benchmark-quick
    powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --launch --port 8765
#>

[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Show-Usage {
    Write-Host "Usage: deploy\quickstart.ps1 [OPTIONS]"
    Write-Host ""
    Write-Host "Modes (default: --verify-only):"
    Write-Host "  --verify-only        Run tan_tissue.cli verify and launch_tan_lab.py --self-test"
    Write-Host "  --benchmark-quick    Run verify, quick CPU scaling benchmark, and --self-test"
    Write-Host "  --launch             Run verify and start the local web hub server"
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  --no-browser         Do not auto-open the web browser (used with --launch)"
    Write-Host "  --port <N>           TCP port for --launch (0..65535; default auto 8765/ephemeral)"
    Write-Host "  --help, -h           Show this help message and exit"
    Write-Host ""
    Write-Host "PowerShell-style aliases (-VerifyOnly, -BenchmarkQuick, -Launch, -NoBrowser, -Port, -Help)"
    Write-Host "are also supported."
}

$Mode = "verify"
$ModeExplicit = $false
$NoBrowser = $false
$Port = $null

$ArgList = @()
if ($null -ne $CliArgs) {
    $ArgList = @($CliArgs)
}

$i = 0
while ($i -lt $ArgList.Count) {
    $arg = [string]$ArgList[$i]
    switch -Regex ($arg) {
        '^(--verify-only|-VerifyOnly)$' {
            if ($ModeExplicit -and $Mode -ne "verify") {
                [Console]::Error.WriteLine("Error: conflicting mode flags specified.")
                exit 2
            }
            $Mode = "verify"
            $ModeExplicit = $true
        }
        '^(--benchmark-quick|-BenchmarkQuick)$' {
            if ($ModeExplicit -and $Mode -ne "benchmark") {
                [Console]::Error.WriteLine("Error: conflicting mode flags specified.")
                exit 2
            }
            $Mode = "benchmark"
            $ModeExplicit = $true
        }
        '^(--launch|-Launch)$' {
            if ($ModeExplicit -and $Mode -ne "launch") {
                [Console]::Error.WriteLine("Error: conflicting mode flags specified.")
                exit 2
            }
            $Mode = "launch"
            $ModeExplicit = $true
        }
        '^(--no-browser|-NoBrowser)$' {
            $NoBrowser = $true
        }
        '^(--port|-Port)=(.+)$' {
            $rawPort = $Matches[2]
            $parsedPort = 0
            if (-not [int]::TryParse($rawPort, [ref]$parsedPort) -or $parsedPort -lt 0 -or $parsedPort -gt 65535) {
                [Console]::Error.WriteLine("Error: --port must be an integer between 0 and 65535 (got '$rawPort').")
                exit 2
            }
            $Port = $parsedPort
        }
        '^(--port|-Port)$' {
            if ($i + 1 -ge $ArgList.Count) {
                [Console]::Error.WriteLine("Error: --port requires an integer argument.")
                exit 2
            }
            $i += 1
            $rawPort = [string]$ArgList[$i]
            $parsedPort = 0
            if (-not [int]::TryParse($rawPort, [ref]$parsedPort) -or $parsedPort -lt 0 -or $parsedPort -gt 65535) {
                [Console]::Error.WriteLine("Error: --port must be an integer between 0 and 65535 (got '$rawPort').")
                exit 2
            }
            $Port = $parsedPort
        }
        '^(--help|-Help|-h|-\?)$' {
            Show-Usage
            exit 0
        }
        default {
            [Console]::Error.WriteLine("Error: unknown argument '$arg'. Run with --help for usage.")
            exit 2
        }
    }
    $i += 1
}

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ScriptDir)) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$RepoRoot = Split-Path -Parent $ScriptDir
$LauncherScript = Join-Path $ScriptDir "launch_tan_lab.py"

if (-not (Test-Path -LiteralPath $LauncherScript -PathType Leaf)) {
    [Console]::Error.WriteLine("Error: launcher script not found at '$LauncherScript'.")
    exit 1
}

function Invoke-PythonProbe {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs,
        [string]$Code
    )
    $allArgs = @()
    if ($null -ne $PrefixArgs -and $PrefixArgs.Count -gt 0) {
        $allArgs += $PrefixArgs
    }
    $allArgs += @("-c", $Code)
    try {
        & $Exe @allArgs *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

function Test-PythonVersion311Plus {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs
    )
    return (Invoke-PythonProbe -Exe $Exe -PrefixArgs $PrefixArgs -Code "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)")
}

function Test-TanTissueImport {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs
    )
    return (Invoke-PythonProbe -Exe $Exe -PrefixArgs $PrefixArgs -Code "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('tan_tissue') is not None else 1)")
}

$CandidateSpecs = @(
    @{ Exe = "python"; Prefix = @() },
    @{ Exe = "py"; Prefix = @("-3.12") },
    @{ Exe = "py"; Prefix = @("-3.11") },
    @{ Exe = "py"; Prefix = @("-3") }
)

$PyExe = $null
$PyPrefix = @()

foreach ($cand in $CandidateSpecs) {
    $cmdInfo = Get-Command $cand.Exe -ErrorAction SilentlyContinue
    if ($null -eq $cmdInfo) {
        continue
    }
    if ((Test-PythonVersion311Plus -Exe $cand.Exe -PrefixArgs $cand.Prefix) -and
        (Test-TanTissueImport -Exe $cand.Exe -PrefixArgs $cand.Prefix)) {
        $PyExe = $cand.Exe
        $PyPrefix = $cand.Prefix
        Write-Host "[quickstart] Using active Python ($($cand.Exe) $($cand.Prefix -join ' ')) with tan_tissue installed."
        break
    }
}

if ($null -eq $PyExe) {
    $VenvDir = Join-Path $RepoRoot ".venv"
    $VenvPython = Join-Path (Join-Path $VenvDir "Scripts") "python.exe"
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        $VenvPythonUnix = Join-Path (Join-Path $VenvDir "bin") "python"
        if (Test-Path -LiteralPath $VenvPythonUnix -PathType Leaf) {
            $VenvPython = $VenvPythonUnix
        }
    }

    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        $BaseExe = $null
        $BasePrefix = @()
        foreach ($cand in $CandidateSpecs) {
            $cmdInfo = Get-Command $cand.Exe -ErrorAction SilentlyContinue
            if ($null -eq $cmdInfo) {
                continue
            }
            if (Test-PythonVersion311Plus -Exe $cand.Exe -PrefixArgs $cand.Prefix) {
                $BaseExe = $cand.Exe
                $BasePrefix = $cand.Prefix
                break
            }
        }
        if ($null -eq $BaseExe) {
            [Console]::Error.WriteLine("Error: Python >= 3.11 is required on PATH (python or py -3.11/-3.12).")
            exit 1
        }
        Write-Host "[quickstart] Creating virtual environment at .venv ..."
        $venvArgs = @() + $BasePrefix + @("-m", "venv", $VenvDir)
        & $BaseExe @venvArgs
        if ($LASTEXITCODE -ne 0) {
            [Console]::Error.WriteLine("Error: failed to create virtual environment at .venv.")
            exit $LASTEXITCODE
        }
    }

    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        [Console]::Error.WriteLine("Error: virtual environment python executable not found.")
        exit 1
    }

    if (-not (Test-TanTissueImport -Exe $VenvPython -PrefixArgs @())) {
        Write-Host "[quickstart] Bootstrapping pip, setuptools, and wheel in .venv ..."
        & $VenvPython -m pip install --upgrade pip "setuptools>=68.0" wheel
        if ($LASTEXITCODE -ne 0) {
            [Console]::Error.WriteLine("Error: pip install --upgrade pip setuptools>=68.0 wheel failed.")
            exit $LASTEXITCODE
        }
        Write-Host "[quickstart] Installing tan-tissue in editable mode into .venv ..."
        Push-Location $RepoRoot
        try {
            & $VenvPython -m pip install -e . --no-build-isolation
            if ($LASTEXITCODE -ne 0) {
                [Console]::Error.WriteLine("Error: pip install -e . --no-build-isolation failed.")
                exit $LASTEXITCODE
            }
        }
        finally {
            Pop-Location
        }
    }
    else {
        Write-Host "[quickstart] Reusing existing .venv with tan_tissue installed."
    }

    $PyExe = $VenvPython
    $PyPrefix = @()
}

if ([string]::IsNullOrWhiteSpace($env:NUMBA_THREADING_LAYER)) {
    $hasTbb = Invoke-PythonProbe -Exe $PyExe -PrefixArgs $PyPrefix -Code "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('tbb') else 1)"
    if ($hasTbb) {
        $env:NUMBA_THREADING_LAYER = "tbb"
    }
    else {
        $env:NUMBA_THREADING_LAYER = "workqueue"
    }
}

if ([string]::IsNullOrWhiteSpace($env:KMP_DUPLICATE_LIB_OK)) {
    $env:KMP_DUPLICATE_LIB_OK = "TRUE"
}

Write-Host "[quickstart] NUMBA_THREADING_LAYER=$($env:NUMBA_THREADING_LAYER) | KMP_DUPLICATE_LIB_OK=$($env:KMP_DUPLICATE_LIB_OK)"

function Invoke-RepoPython {
    param([string[]]$ScriptArgs)
    $allArgs = @() + $PyPrefix + $ScriptArgs
    & $PyExe @allArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

Push-Location $RepoRoot
try {
    Write-Host "[quickstart] Running formal invariant verification (tan_tissue.cli verify)..."
    Invoke-RepoPython -ScriptArgs @("-m", "tan_tissue.cli", "verify")

    if ($Mode -eq "verify") {
        Write-Host "[quickstart] Running local lab self-test (launch_tan_lab.py --self-test)..."
        Invoke-RepoPython -ScriptArgs @($LauncherScript, "--self-test")
        Write-Host "[quickstart] Verification complete."
    }
    elseif ($Mode -eq "benchmark") {
        Write-Host "[quickstart] Running quick CPU O(N) benchmark (--scales 1000 5000 --steps 3)..."
        Invoke-RepoPython -ScriptArgs @("-m", "tan_tissue.cli", "bench", "--scales", "1000", "5000", "--steps", "3")
        Write-Host "[quickstart] Running local lab self-test (launch_tan_lab.py --self-test)..."
        Invoke-RepoPython -ScriptArgs @($LauncherScript, "--self-test")
        Write-Host "[quickstart] Benchmark and verification complete."
    }
    elseif ($Mode -eq "launch") {
        Write-Host "[quickstart] Starting TAN-Tissue Lab Hub..."
        $launchArgs = @($LauncherScript)
        if ($NoBrowser) {
            $launchArgs += "--no-browser"
        }
        if ($null -ne $Port) {
            $launchArgs += @("--port", "$Port")
        }
        Invoke-RepoPython -ScriptArgs $launchArgs
    }
}
finally {
    Pop-Location
}
