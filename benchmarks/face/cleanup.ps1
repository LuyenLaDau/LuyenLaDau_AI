$ErrorActionPreference = 'Stop'
$imageName = 'luyenladau-fddb-evaluator:7051c776'
$imageDetails = docker image inspect $imageName
if ($LASTEXITCODE -ne 0) {
    throw 'Evaluator image not found, or Docker is not running. No images were removed.'
}
$imageMetadata = ($imageDetails | ConvertFrom-Json)[0]
if ($imageMetadata.Config.Labels.'fddb.revision' -ne '7051c776b21da2aaf0d6b9e96407dc651e5006a8') {
    throw 'Image does not have the expected FDDB label. Refusing to remove it.'
}
# No --force, no prune: never remove unrelated containers, images or volumes.
docker image rm $imageName
if ($LASTEXITCODE -ne 0) {
    throw 'Cannot remove evaluator image while it is in use. Wait for evaluate to finish and retry.'
}
Write-Host 'FDDB evaluator image removed. Reports, predictions, Python environment and dataset are preserved.'
Write-Host 'Docker may retain build cache/shared base layers. This script does not prune shared Docker storage.'
