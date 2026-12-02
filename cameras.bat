@echo off
setlocal
title DCCP Cameras
cd /d "%~dp0"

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

echo DCCP CAMERAS: find your webcams and choose the attendance scanner's camera.
echo Close the attendance scanner first; Windows lets only one app use a camera.
echo.

".venv\Scripts\python.exe" -m src.cameras %*

echo.
pause
