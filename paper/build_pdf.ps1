[CmdletBinding()]
param(
    [switch]$SkipFigures,
    [switch]$SkipQA
)

$ErrorActionPreference = "Stop"

$PaperDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $PaperDir

try {
    Write-Host "=== TAN-Tissue Manuscript Build Pipeline ($PaperDir) ==="

    if (-not $SkipFigures) {
        Write-Host "[1/6] Generating vector figures via generate_paper_figures.py ..."
        python generate_paper_figures.py
        if ($LASTEXITCODE -ne 0) {
            throw "generate_paper_figures.py failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host "[1/6] Skipping figure generation (-SkipFigures)"
    }

    Write-Host "[2/6] Running pdflatex (pass 1) ..."
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex pass 1 failed with exit code $LASTEXITCODE"
    }

    Write-Host "[3/6] Running bibtex ..."
    bibtex main
    if ($LASTEXITCODE -ne 0) {
        throw "bibtex failed with exit code $LASTEXITCODE"
    }

    Write-Host "[4/6] Running pdflatex (pass 2) ..."
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex pass 2 failed with exit code $LASTEXITCODE"
    }

    Write-Host "[5/6] Running pdflatex (pass 3) ..."
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex pass 3 failed with exit code $LASTEXITCODE"
    }

    if (-not $SkipQA) {
        Write-Host "[6/6] Running automated QA & log audit via qa_paper.py ..."
        python qa_paper.py --skip-compile --audit-log
        if ($LASTEXITCODE -ne 0) {
            throw "qa_paper.py failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host "[6/6] Skipping QA suite (-SkipQA)"
    }

    Write-Host "=== Build completed successfully: $(Join-Path $PaperDir 'main.pdf') ==="
}
finally {
    Pop-Location
}
