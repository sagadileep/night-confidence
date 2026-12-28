@echo off
cd /d "%~dp0"
echo Checking the helpers ...
py -m pip install --user --quiet --disable-pip-version-check onnxruntime-directml==1.24.4 numpy opencv-python
py animals_version\live.py "%~dp0." 2> log_errors.txt
if errorlevel 1 type log_errors.txt
echo.
echo Write "done" to Claude. If you see an error above, write "stopped", I read the reason myself.
pause
