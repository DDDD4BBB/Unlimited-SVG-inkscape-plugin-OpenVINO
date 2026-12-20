[CmdletBinding()]
param(
    [string]$Version = '0.1.0',
    [string]$OpenVino,
    [string]$OpenVinoLicenses
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cargo = Join-Path $root 'rust/Cargo.toml'
if (-not $OpenVino) { $OpenVino = Join-Path $root 'ov/.venv/Lib/site-packages/openvino/libs' }
$OpenVino = (Resolve-Path -LiteralPath $OpenVino).Path
if (-not $OpenVinoLicenses) {
    $sitePackages = Split-Path (Split-Path $OpenVino)
    $distribution = Get-ChildItem -LiteralPath $sitePackages -Filter 'openvino-*.dist-info' -Directory |
        Select-Object -First 1
    if (!$distribution) { throw 'Specify -OpenVinoLicenses for this SDK' }
    $OpenVinoLicenses = Join-Path $distribution.FullName 'licenses'
}

$name = "Unlimited-SVG-$Version-windows-x64"
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw 'Version must have the form major.minor.patch' }
$staging = Join-Path $root "outputs/$name"
if (Test-Path -LiteralPath $staging) { throw "Staging directory already exists: $staging" }
New-Item -ItemType Directory -Force -Path $staging | Out-Null
foreach ($dir in 'inkscape','bin','runtime','licenses') {
    New-Item -ItemType Directory -Path (Join-Path $staging $dir) | Out-Null
}

foreach ($file in 'unlimited-svg.inx','install.ps1') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination (Join-Path $staging 'inkscape')
}
foreach ($file in 'unlimited-svg.exe','unlimited-svg-inkscape.exe') {
    Copy-Item -LiteralPath (Join-Path $root "rust/target/release/$file") -Destination (Join-Path $staging 'bin')
}
foreach ($file in 'openvino.dll','openvino_c.dll','openvino_intel_gpu_plugin.dll',
                 'openvino_ir_frontend.dll','tbb12.dll','tbbmalloc.dll') {
    Copy-Item -LiteralPath (Join-Path $OpenVino $file) -Destination (Join-Path $staging 'runtime')
}
Copy-Item -LiteralPath $OpenVinoLicenses -Destination (Join-Path $staging 'licenses/openvino') -Recurse

$metadata = cargo metadata --format-version 1 --manifest-path $cargo --locked --offline --filter-platform x86_64-pc-windows-msvc
if ($LASTEXITCODE) { throw 'Cannot read Rust dependency metadata' }
foreach ($dependency in ($metadata | ConvertFrom-Json).packages) {
    if (!$dependency.source) { continue }
    $library = Split-Path $dependency.manifest_path
    $notices = Get-ChildItem -LiteralPath $library -File |
        Where-Object Name -Match '^(license|licence|copying|notice)([-_.]|$)'
    if ($notices) {
        $destination = Join-Path $staging ('licenses/{0}-{1}' -f $dependency.name, $dependency.version)
        New-Item -ItemType Directory -Path $destination | Out-Null
        $notices | Copy-Item -Destination $destination
    }
}
Copy-Item -LiteralPath (Join-Path $root 'README.md') -Destination $staging
Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $staging
$archive = "$staging.zip"
Compress-Archive -LiteralPath $staging -DestinationPath $archive
Write-Output $archive
