$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Workers = 1

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $py = $venvPy
} else {
    $py = "python"
}
$inp = Join-Path $PSScriptRoot "batch_input"
$out = Join-Path $PSScriptRoot "batch_output"
$cfg = Join-Path $PSScriptRoot "sport_classifier\configs\tier3_cpu.yaml"
$csv = Join-Path $out "svodnaya.csv"
if (-not (Test-Path $inp)) {
    New-Item -ItemType Directory -Path $inp | Out-Null
}
if (-not (Test-Path $out)) {
    New-Item -ItemType Directory -Path $out | Out-Null
}

& $py -m sport_classifier.batch `
    --videos-dir $inp `
    --out-dir $out `
    --config $cfg `
    --manifest $csv `
    --workers $Workers

exit $LASTEXITCODE
