@echo off

if /i "%cd%"=="C:\Windows\System32" (
    color 0C
    echo Applio does not require administrator permissions and should be run as a regular user.
    echo.
    pause
    exit /b 1
)

setlocal
for %%F in ("%~dp0.") do set "folder_name=%%~nF"
set "APPLIO_CONFIG_DIR=%~dp0..\.local-runtime\applio-config"

title %folder_name%

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe app.py --open
) else if exist env\python.exe (
    env\python.exe app.py --open
) else (
    echo Please set up '.venv' or run 'run-install.bat' first to set up the environment.
    pause
    exit /b 1
)
echo.
pause
