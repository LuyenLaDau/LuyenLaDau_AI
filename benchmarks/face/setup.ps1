param([switch]$Mirror)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Push-Location $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv-face/Scripts/python.exe')) {
        python -m venv --system-site-packages .venv-face
        if ($LASTEXITCODE -ne 0) { throw 'Cannot create Python environment' }
    }
    $facePython = Join-Path $projectRoot '.venv-face/Scripts/python.exe'
    & $facePython -m pip install -r benchmarks/face/requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    if ($Mirror) { & $facePython -m benchmarks.face.prepare_fddb --mirror }
    else { & $facePython -m benchmarks.face.prepare_fddb }
    if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed. If official DNS is unavailable, rerun with -Mirror.' }
    $evaluatorSource = Join-Path $projectRoot 'data/fddb-evaluator-source'
    $sourceRevision = '7051c776b21da2aaf0d6b9e96407dc651e5006a8'
    if (-not (Test-Path -LiteralPath $evaluatorSource)) {
        git clone https://github.com/imistyrain/fddb.git $evaluatorSource
        if ($LASTEXITCODE -ne 0) { throw 'Cannot download evaluator source' }
        git -C $evaluatorSource checkout --detach $sourceRevision
        if ($LASTEXITCODE -ne 0) { throw 'Cannot pin evaluator revision' }
    }
    $actualRevision = git -C $evaluatorSource rev-parse HEAD
    if ($actualRevision -ne $sourceRevision) { throw 'Evaluator source revision mismatch; use a separate clean checkout at the documented revision.' }
    $sourceChanges = git -C $evaluatorSource status --porcelain
    if ($sourceChanges) { throw 'Evaluator source has local changes; refusing to build an unrecorded variant.' }
    docker build -f benchmarks/face/evaluator.Dockerfile -t luyenladau-fddb-evaluator:7051c776 $evaluatorSource
    if ($LASTEXITCODE -ne 0) { throw 'Evaluator build failed. Start Docker Desktop and retry.' }
    Write-Host 'Setup complete. To run: .\benchmarks\face\evaluate.ps1'
} finally {
    Pop-Location
}
