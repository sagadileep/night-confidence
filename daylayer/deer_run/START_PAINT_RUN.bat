@echo off
title Night Confidence - the paint run
cd /d "%~dp0"
wsl -d Ubuntu -u root -- bash run_paint.sh
echo.
pause
