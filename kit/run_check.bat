@echo off
rem Open RR GPU check: runs run_check.ps1 next to this file and waits for a key at the end
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_check.ps1"
pause
