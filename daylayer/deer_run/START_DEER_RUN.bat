@echo off
title Night Confidence - the deer run
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run_deer.sh
echo.
pause
