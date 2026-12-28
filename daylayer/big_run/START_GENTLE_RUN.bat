@echo off
title Night Confidence - the gentle run
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run_gentle.sh
echo.
pause
