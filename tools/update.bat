@echo off
setlocal

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

rem When handed off from the game with -Relaunch, auto-close on success so the game takes focus,
rem while still pausing on any error so the user can read the message.
set "IS_RELAUNCH=0"
echo %* | find /i "-Relaunch" >nul 2>&1
if not errorlevel 1 set "IS_RELAUNCH=1"

if "%EXIT_CODE%" NEQ "0" (
    echo.
    pause
    exit /b %EXIT_CODE%
)

if "%IS_RELAUNCH%"=="1" (
    exit /b 0
)

rem Pause only when double-clicked from Windows Explorer (cmd invoked with /c)
echo %CMDCMDLINE% | find /i "/c" >nul 2>&1
if not errorlevel 1 (
    echo.
    pause
)

exit /b %EXIT_CODE%
