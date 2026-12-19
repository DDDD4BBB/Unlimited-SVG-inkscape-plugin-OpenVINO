[CmdletBinding()]
param(
    [string]$Inkscape = 'C:/Program Files/Inkscape/bin/inkscape.com',
    [string]$ProfileDirectory,
    [string]$OpenVino,
    [string]$Artifacts,
    [string]$Executable
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OpenVino) { $OpenVino = Join-Path $root 'ov/.venv/Lib/site-packages/openvino/libs' }
if (-not $Artifacts) { $Artifacts = Join-Path $root 'artifacts' }
if (-not $Executable) { $Executable = Join-Path $root 'rust/target/release/unlimited-svg-inkscape.exe' }
$Artifacts = (Resolve-Path -LiteralPath $Artifacts).Path
$Executable = (Resolve-Path -LiteralPath $Executable).Path
if (-not $ProfileDirectory) {
    $ProfileDirectory = (& $Inkscape --user-data-directory | Select-Object -Last 1).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $ProfileDirectory) { throw 'Cannot find the Inkscape user profile' }
}

$libraries = @(
    'openvino.dll', 'openvino_c.dll', 'openvino_intel_gpu_plugin.dll',
    'openvino_ir_frontend.dll', 'tbb12.dll', 'tbbmalloc.dll'
)
foreach ($lib in $libraries) {
    if (-not (Test-Path -LiteralPath (Join-Path $OpenVino $lib) -PathType Leaf)) {
        throw "Missing OpenVINO library $lib in $OpenVino"
    }
}
foreach ($file in 'full/sam.xml','int8/prefix1.xml','rust/merged_fp16.xml','rust/merged_int8.xml') {
    if (-not (Test-Path -LiteralPath (Join-Path $Artifacts $file) -PathType Leaf)) {
        throw "Missing model artifact $file in $Artifacts"
    }
}

$target = Join-Path $ProfileDirectory 'extensions/unlimited-svg'
New-Item -ItemType Directory -Force -Path $target | Out-Null
foreach ($lib in $libraries) {
    Copy-Item -LiteralPath (Join-Path $OpenVino $lib) -Destination (Join-Path $target $lib)
}
Copy-Item -LiteralPath $Executable -Destination (Join-Path $target 'unlimited-svg-inkscape.exe')
Set-Content -LiteralPath (Join-Path $target 'artifacts.txt') -Value $Artifacts -Encoding utf8NoBOM
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'unlimited-svg.inx') -Destination $target
Write-Output $target
