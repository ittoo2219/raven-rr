@echo off
rem RAVEN RR GPU check: runs run_check.ps1 next to this file and waits for a key at the end
rem Exit code: that of run_check.ps1 (0 passed, 1 failed, 2 could not be run here)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_check.ps1"
set RAVEN_RC=%ERRORLEVEL%
pause
exit /b %RAVEN_RC%
