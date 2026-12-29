@echo off
title Night Confidence - the far run
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run_far.sh
echo.
pause
