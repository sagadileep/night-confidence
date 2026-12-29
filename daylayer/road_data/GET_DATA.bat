@echo off
title Night Confidence - load the new data
cd /d "%~dp0"
py get_data.py
echo.
pause
