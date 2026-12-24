#requires -Version 5.1
<#
.SYNOPSIS
  Install KineT-rex Super (ktx) for the current user on Windows.

.DESCRIPTION
  Builds dist\ktx.exe with build.ps1 when it is missing, then copies it to
  %LOCALAPPDATA%\Programs\ktx\ktx.exe. Nothing is written outside your user
  profile and PATH is only changed when -AddToPath is given.

.PARAMETER AddToPath
  Append the install folder to your user PATH (new terminals see `ktx`).

.PARAMETER Force
  Rebuild even if dist\ktx.exe exists.

.PARAMETER SkipTests
  Passed through to build.ps1 when a build is needed.
#>
param(
    [switch]$AddToPath,
    [switch]$Force,
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$exe = Join-Path $root "dist\ktx.exe"
if ($Force -or -not (Test-Path $exe)) {
    Write-Host "==> building dist\ktx.exe"
    $args = @()
    if ($SkipTests) { $args += "-SkipTests" }
    & (Join-Path $root "build.ps1") @args
    if (-not (Test-Path $exe)) { throw "build did not produce $exe" }
}

$dest = Join-Path $env:LOCALAPPDATA "Programs\ktx"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$target = Join-Path $dest "ktx.exe"
Copy-Item -Path $exe -Destination $target -Force
Write-Host "installed: $target"

if ($AddToPath) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $parts = $userPath -split ';' | Where-Object { $_ }
    if ($parts -notcontains $dest) {
        $newPath = (($parts + $dest) -join ';')
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Host "added to your user PATH - open a new terminal and run: ktx version"
    } else {
        Write-Host "already on your user PATH - run: ktx version"
    }
} else {
    Write-Host "run with -AddToPath to put $dest on your user PATH"
    Write-Host "or start it now:  & '$target' home"
}
