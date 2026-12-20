[CmdletBinding()]
param(
    [string]$Inkscape = 'C:/Program Files/Inkscape/bin/inkscape.com',
    [string]$ProfileDirectory,
    [string]$OpenVino,
    [string]$Artifacts,
    [string]$Executable,
    [string]$ProbeExecutable
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OpenVino) {
    $OpenVino = Join-Path $root 'runtime'
    if (-not (Test-Path -LiteralPath $OpenVino -PathType Container)) {
        $OpenVino = Join-Path $root 'ov/.venv/Lib/site-packages/openvino/libs'
    }
}
if (-not $Artifacts) { $Artifacts = Join-Path $root 'artifacts' }
if (-not $Executable) {
    $Executable = Join-Path $root 'bin/unlimited-svg-inkscape.exe'
    if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
        $Executable = Join-Path $root 'rust/target/release/unlimited-svg-inkscape.exe'
    }
}
$Artifacts = (Resolve-Path -LiteralPath $Artifacts).Path
$Executable = (Resolve-Path -LiteralPath $Executable).Path
if (-not $ProbeExecutable) { $ProbeExecutable = Join-Path (Split-Path $Executable) 'unlimited-svg.exe' }
$ProbeExecutable = (Resolve-Path -LiteralPath $ProbeExecutable).Path
$OpenVino = (Resolve-Path -LiteralPath $OpenVino).Path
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

Write-Host 'Checking the actual FP16 and INT8 models on OpenVINO devices…'
$previousPath = $env:PATH
try {
    $env:PATH = "$OpenVino;$previousPath"
    $report = & $ProbeExecutable devices --artifacts $Artifacts --json
    if ($LASTEXITCODE) { throw 'OpenVINO device check failed' }
} finally {
    $env:PATH = $previousPath
}
$checked = @($report | ConvertFrom-Json)
[xml]$inx = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'unlimited-svg.inx') -Raw
$parameters = $inx.DocumentElement
$deviceMenu = $parameters.ChildNodes | Where-Object { $_.LocalName -eq 'param' -and $_.GetAttribute('name') -eq 'device' }
foreach ($option in @($deviceMenu.ChildNodes)) { $option.ParentNode.RemoveChild($option) | Out-Null }
$available = [Collections.Generic.HashSet[string]]::new()
$preferredProfile = $null
foreach ($device in $checked) {
    $passed = @()
    foreach ($check in $device.checks) {
        if ($check.error) {
            $reason = $check.error -split '\r?\n' | Where-Object { $_.Trim() } | Select-Object -Last 1
            Write-Host ("{0} {1}: {2}" -f $device.id, $check.profile.ToUpperInvariant(), $reason)
        } else {
            Write-Host ("{0} {1}: OK ({2})" -f $device.id, $check.profile.ToUpperInvariant(), $device.name)
            $passed += $check.profile.ToUpperInvariant()
            $null = $available.Add($check.profile)
            if (-not $preferredProfile) { $preferredProfile = $check.profile }
        }
    }
    if ($passed.Count) {
        $option = $inx.CreateElement('option', $deviceMenu.NamespaceURI)
        $option.SetAttribute('value', $device.id)
        $option.InnerText = "{0} — {1} ({2})" -f $device.id, $device.name, ($passed -join ', ')
        $deviceMenu.AppendChild($option) | Out-Null
    }
}
if (!$deviceMenu.HasChildNodes) { throw 'No GPU passed the Unlimited-SVG model check. The existing installation was kept.' }
$profileMenu = $parameters.ChildNodes | Where-Object { $_.LocalName -eq 'param' -and $_.GetAttribute('name') -eq 'profile' }
foreach ($option in @($profileMenu.ChildNodes)) {
    $value = $option.GetAttribute('value')
    if (!$available.Contains($value)) {
        $profileMenu.RemoveChild($option) | Out-Null
    } elseif ($value -eq $preferredProfile) {
        $profileMenu.PrependChild($option) | Out-Null
    }
}

$target = Join-Path $ProfileDirectory 'extensions/unlimited-svg'
New-Item -ItemType Directory -Force -Path $target | Out-Null
foreach ($lib in $libraries) {
    Copy-Item -LiteralPath (Join-Path $OpenVino $lib) -Destination (Join-Path $target $lib)
}
Copy-Item -LiteralPath $Executable -Destination (Join-Path $target 'unlimited-svg-inkscape.exe')
Set-Content -LiteralPath (Join-Path $target 'artifacts.txt') -Value $Artifacts -Encoding utf8NoBOM
Set-Content -LiteralPath (Join-Path $target 'devices.json') -Value $report -Encoding utf8NoBOM
$inx.Save((Join-Path $target 'unlimited-svg.inx'))
Write-Output $target
