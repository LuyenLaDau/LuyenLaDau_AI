param(
    [string]$Output,
    [ValidateRange(1, 2845)][int]$Limit = 2845,
    [switch]$EvaluateOnly,
    [switch]$RemoveEvaluatorAfterRun
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Push-Location $projectRoot
try {
    if (-not $Output) {
        if ($EvaluateOnly) { throw 'Pass the existing run directory with -Output when using -EvaluateOnly.' }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $Output = Join-Path (Split-Path $projectRoot -Parent) "reports/face-fddb-$stamp"
    }
    $facePython = Join-Path $projectRoot '.venv-face/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $facePython)) { throw 'Run benchmarks/face/setup.ps1 -Mirror first.' }
    docker image inspect luyenladau-fddb-evaluator:7051c776 --format '{{.Id}}'
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and run setup.ps1 if the evaluator image is missing.' }
    $runArguments = @('-u', '-m', 'benchmarks.face.run_fddb', '--output', $Output, '--evaluator-image', 'luyenladau-fddb-evaluator:7051c776')
    if ($Limit -lt 2845) { $runArguments += @('--limit', "$Limit") }
    if ($EvaluateOnly) { $runArguments += '--evaluate-only' }
    Write-Host "Starting FDDB evaluation. Output: $Output"
    & $facePython @runArguments
    if ($LASTEXITCODE -ne 0) { throw "Experiment did not complete. See logs in $Output. Existing predictions can be scored using -EvaluateOnly." }
    Write-Host "Results: $Output"
    if ($RemoveEvaluatorAfterRun) { & (Join-Path $PSScriptRoot 'cleanup.ps1') }
} finally {
    Pop-Location
}
