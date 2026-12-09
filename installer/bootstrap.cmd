@echo off
rem Live Translator setup: the installer unpacks here and runs bootstrap.ps1 with PowerShell.
rem (ASCII only: cmd reads this file in the system code page)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1" %*
exit /b %ERRORLEVEL%
