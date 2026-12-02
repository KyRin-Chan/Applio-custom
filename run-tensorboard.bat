@echo off
setlocal
set "APPLIO_CONFIG_DIR=%~dp0..\.local-runtime\applio-config"
title Tensorboard

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe core.py tensorboard
) else if exist env\python.exe (
    env\python.exe core.py tensorboard
) else (
    echo Please set up '.venv' or run 'run-install.bat' first to set up the environment.
    pause
    exit /b 1
)
echo.
pause
