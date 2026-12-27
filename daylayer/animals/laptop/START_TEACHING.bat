@echo off
title Night Confidence - teaching animals on this laptop
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run.sh
echo.
pause
