#requires -Version 5.1
<#
.SYNOPSIS
  Install RAPTOR (raptor) for the current user on Windows.

.DESCRIPTION
  Builds dist\raptor.exe with build.ps1 when it is missing, then copies it to
  %LOCALAPPDATA%\Programs\raptor\raptor.exe, runs `raptor setup --yes` (unless
  -NoSetup is given), and optionally adds the install folder to your user PATH
  and creates Desktop + Start Menu shortcuts.

.PARAMETER AddToPath
  Append the install folder to your user PATH (new terminals see `raptor`).

.PARAMETER Shortcut
  Create Desktop and Start Menu shortcuts (RAPTOR.lnk) pointing to raptor.exe.

.PARAMETER Force
  Rebuild even if dist\raptor.exe exists.

.PARAMETER SkipTests
  Passed through to build.ps1 when a build is needed.

.PARAMETER NoSetup
  Skip running `raptor setup --yes` after installing.
#>
param(
    [switch]$AddToPath,
    [switch]$Shortcut,
    [switch]$Force,
    [switch]$SkipTests,
    [switch]$NoSetup
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$exe = Join-Path $root "dist\raptor.exe"
if ($Force -or -not (Test-Path $exe)) {
    Write-Host "==> building dist\raptor.exe"
    $buildParams = @{}
    if ($SkipTests) { $buildParams.SkipTests = $true }
    & (Join-Path $root "build.ps1") @buildParams
    if (-not (Test-Path $exe)) { throw "build did not produce $exe" }
}

$dest = Join-Path $env:LOCALAPPDATA "Programs\raptor"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$target = Join-Path $dest "raptor.exe"

$running = @(Get-Process -Name "raptor" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -and ($_.Path -ieq $target)
})
if ($running.Count -gt 0) {
    Write-Host "==> stopping running raptor process(es) at $target ($($running.Id -join ', '))"
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    $running | Wait-Process -Timeout 5 -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 200
}

Copy-Item -Path $exe -Destination $target -Force
Write-Host "installed: $target"

if (-not $NoSetup) {
    Write-Host "==> configuring RAPTOR defaults (setup --yes)"
    $setupArgs = @("setup", "--yes")
    $localModelsHere = Join-Path $root "local-models"
    $localModelsSibling = Join-Path $root "..\local-models"
    if (Test-Path $localModelsHere) {
        $setupArgs += @("--models-dir", (Resolve-Path $localModelsHere).Path)
    } elseif (Test-Path $localModelsSibling) {
        $setupArgs += @("--models-dir", (Resolve-Path $localModelsSibling).Path)
    }
    try {
        & $target @setupArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "raptor setup exited with code $LASTEXITCODE"
        }
    } catch {
        Write-Warning "raptor setup failed: $_"
    }
}

if ($Shortcut) {
    $desktopDir = [Environment]::GetFolderPath("Desktop")
    $startMenuDir = [Environment]::GetFolderPath("Programs")
    $lnkPaths = @()
    if ($desktopDir) { $lnkPaths += (Join-Path $desktopDir "RAPTOR.lnk") }
    if ($startMenuDir) { $lnkPaths += (Join-Path $startMenuDir "RAPTOR.lnk") }

    if ($lnkPaths.Count -gt 0) {
        $wsh = New-Object -ComObject WScript.Shell
        foreach ($lnkPath in $lnkPaths) {
            $sc = $wsh.CreateShortcut($lnkPath)
            $sc.TargetPath = $target
            $sc.Arguments = "shell"
            $sc.WorkingDirectory = $env:USERPROFILE
            $sc.Description = "RAPTOR - Local AI Cockpit"
            $sc.IconLocation = "$target,0"
            $sc.Save()
            Write-Host "shortcut: $lnkPath"
        }
    }
}

if ($AddToPath) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $parts = $userPath -split ';' | Where-Object { $_ }
    if ($parts -notcontains $dest) {
        $newPath = (($parts + $dest) -join ';')
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Host "added to your user PATH - open a new terminal and run: raptor version"
    } else {
        Write-Host "already on your user PATH - run: raptor version"
    }
} else {
    Write-Host "run with -AddToPath to put $dest on your user PATH"
    Write-Host "or start it now:  & '$target' home"
}
