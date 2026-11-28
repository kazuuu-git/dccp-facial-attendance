@echo off
setlocal
title DCCP Employee Portal
cd /d "%~dp0"

set "DCCP_DB_PATH=%~dp0data\attendance-webcam-test.db"
if not defined DCCP_PORTAL_HOST set "DCCP_PORTAL_HOST=0.0.0.0"
if not defined DCCP_PORTAL_PORT set "DCCP_PORTAL_PORT=8600"

if not exist ".venv\.dccp-setup-complete" (
    echo The project environment is not set up yet.
    echo Running "START FIRST.bat" now - this is a one-time setup.
    echo.
    call "%~dp0START FIRST.bat"
)
if not exist ".venv\.dccp-setup-complete" (
    echo Setup did not finish. Fix the error shown above,
    echo then run this launcher again.
    pause
    exit /b 1
)

echo Starting DCCP EMPLOYEE PORTAL (PWA)
echo Database: %DCCP_DB_PATH%
echo Local URL: http://localhost:%DCCP_PORTAL_PORT%
echo Binding:   %DCCP_PORTAL_HOST%:%DCCP_PORTAL_PORT%
echo Close this window or press Ctrl+C to stop it.
echo.

".venv\Scripts\python.exe" -m src.portal --host "%DCCP_PORTAL_HOST%" --port "%DCCP_PORTAL_PORT%" %*

set "RESULT=%ERRORLEVEL%"
echo.
echo Employee portal stopped. Exit code: %RESULT%
pause
exit /b %RESULT%
