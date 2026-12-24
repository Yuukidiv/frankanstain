@echo off
setlocal
cd /d "%~dp0"
call run.cmd --backend mujoco --native %*
exit /b %errorlevel%
