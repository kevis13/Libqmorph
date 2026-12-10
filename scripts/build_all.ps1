# Reproducible build, test, and C-ABI verification script for libqmorph (Windows MSVC)
$ErrorActionPreference = 'Stop'

if ($env:CARGO_HOME) {
    $env:PATH = "$env:CARGO_HOME\bin;$env:PATH"
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "=== 1. Debug + Release Native Library & CLI Builds ==="
cargo build
cargo build --release

Write-Host "=== 2. Running Full Automated Test Suite (Release) ==="
cargo test --release

Write-Host "=== 3. Compiling & Running C-ABI Integration Test (MSVC) ==="
$vsDevCmd = $null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsInstall) {
        $candidate = Join-Path $vsInstall "Common7\Tools\VsDevCmd.bat"
        if (Test-Path $candidate) { $vsDevCmd = $candidate }
    }
}

if ($vsDevCmd) {
    $objOut = Join-Path $root "target\release\c_integration.obj"
    cmd /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 && cl /nologo /W4 /I include /Fo`"$objOut`" examples\c_integration.c target\release\qmorph.dll.lib /Fe:target\release\c_integration.exe && target\release\c_integration.exe"
    if ($LASTEXITCODE -ne 0) { throw "C-ABI integration test failed" }
} else {
    Write-Warning "MSVC VsDevCmd.bat not found; skipping C-ABI compile check."
}

Write-Host "=== Done ==="
