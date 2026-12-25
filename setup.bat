@echo off
setlocal
echo ==^> Running RAPTOR Windows Setup...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -AddToPath -Shortcut %*
set "RC=%ERRORLEVEL%"
echo.
if %RC% neq 0 (
    echo Setup failed with exit code %RC%.
) else (
    echo Setup complete! You can now launch RAPTOR from your Desktop, Start Menu, or any terminal.
)
pause
exit /b %RC%
