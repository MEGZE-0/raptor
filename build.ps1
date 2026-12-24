#requires -Version 5.1
<#
.SYNOPSIS
  Build KineT-rex Super (ktx) for Windows -> dist\ktx.exe

.DESCRIPTION
  Creates/reuses .venv, installs test + build dependencies, runs the unit tests,
  then builds a single-file console executable with PyInstaller.

.PARAMETER Python
  Python 3.10+ launcher to create the venv with (default: py -3.11 if present, else python).

.PARAMETER SkipTests
  Skip pytest.

.EXAMPLE
  .\build.ps1
  .\build.ps1 -Clean
#>
param(
    [string]$Python = "",
    [switch]$Clean,
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not $Python) {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) { $Python = "py"; $pyArgs = @("-3") } else { $Python = "python"; $pyArgs = @() }
} else { $pyArgs = @() }

$venv = Join-Path $root ".venv"
$vpy = Join-Path $venv "Scripts\python.exe"
if ($Clean -and (Test-Path $venv)) { Remove-Item -Recurse -Force $venv }
if (-not (Test-Path $vpy)) {
    Write-Host "==> creating venv"
    & $Python @pyArgs -m venv $venv
}
Write-Host "==> installing dependencies"
& $vpy -m pip install --quiet --upgrade pip
& $vpy -m pip install --quiet pytest psutil pillow pyinstaller

if (-not $SkipTests) {
    Write-Host "==> running unit tests"
    & $vpy -X utf8 -m pytest ktx/tests -q
    if ($LASTEXITCODE -ne 0) { throw "tests failed" }
}

Write-Host "==> building dist\ktx.exe"
& $vpy -m PyInstaller --noconfirm --clean packaging/ktx.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$exe = Join-Path $root "dist\ktx.exe"
$size = [math]::Round((Get-Item $exe).Length / 1MB, 1)
Write-Host "==> built $exe ($size MB)"
Write-Host "    smoke test:  .\dist\ktx.exe version"
