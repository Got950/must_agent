@echo off
REM Double-click this file — NOT run.ps1 (Notepad opens .ps1 on many PCs).
cd /d "%~dp0"
REM Reclaim port 8000 inside PowerShell so env is always visible to run.ps1.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$env:MUST_AGENT_KILL_PORT_8000='1'; & '%~dp0run.ps1'"
if errorlevel 1 pause
