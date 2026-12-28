<#
.SYNOPSIS
    Portable PowerShell wrapper for the 18-module TAN-Tissue Lean 4 verification suite.
.DESCRIPTION
    Delegates static integrity auditing (UTF-8 no-BOM, LF line endings, zero sorry/admit/
    native_decide/custom axiom, import integrity, SHA-256 certificate verification) and
    optional Lake kernel builds to `formal_lean4/ci_verify_lean.py` with zero hardcoded
    host-specific paths.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File formal_lean4/verify_all_lean.ps1
    powershell -ExecutionPolicy Bypass -File formal_lean4/verify_all_lean.ps1 -BuildKernel
#>
param(
    [switch]$BuildKernel,
    [string]$PythonExe = "python"
)

$ErrorActionPreference = 'Stop'
$RepoFormalDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VerifierScript = Join-Path $RepoFormalDir "ci_verify_lean.py"

if (-not (Test-Path -LiteralPath $VerifierScript)) {
    Write-Error "Missing verifier script: $VerifierScript"
    exit 1
}

if ($BuildKernel) {
    & $PythonExe -B $VerifierScript --ci-build
} else {
    & $PythonExe -B $VerifierScript --static-only
}
exit $LASTEXITCODE
