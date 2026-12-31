@echo off
title Night Confidence - the larger picture on the night rides
cd /d "%~dp0"
rem keeps Windows awake as long as this window is open
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=Add-Type -Name P -Namespace W -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void]$t::SetThreadExecutionState([uint32]2147483649); wsl -d Ubuntu -u root -- bash run_big.sh"
echo.
pause
