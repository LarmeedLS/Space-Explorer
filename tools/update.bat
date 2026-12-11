@echo off
setlocal

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

rem Pause only when double-clicked from Windows Explorer (cmd invoked with /c)
echo %CMDCMDLINE% | find /i "/c" >nul 2>&1
if not errorlevel 1 (
    echo.
    pause
)

exit /b %EXIT_CODE%
