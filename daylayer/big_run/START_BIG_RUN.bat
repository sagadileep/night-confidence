@echo off
title Night Confidence - the big run
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run.sh
echo.
pause
