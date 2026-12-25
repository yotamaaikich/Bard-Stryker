@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :check_deps

echo Setting up virtual environment...
where py >nul 2>&1
if errorlevel 1 goto :try_uv
py -3.12 -m venv .venv >nul 2>&1
if exist ".venv\Scripts\python.exe" goto :install_pip
py -3.13 -m venv .venv >nul 2>&1
if exist ".venv\Scripts\python.exe" goto :install_pip

:try_uv
where uv >nul 2>&1
if errorlevel 1 goto :no_python
uv sync --locked --no-dev
if errorlevel 1 goto :install_failed
if exist ".venv\Scripts\python.exe" goto :run

:no_python
echo.
echo [ERROR] Python 3.12 (or 3.13) or uv is required to run BIRD STRIKER.
echo Please install Python 3.12 from https://www.python.org/downloads/
echo or install uv from https://docs.astral.sh/uv/
echo.
pause
exit /b 1

:check_deps
".venv\Scripts\python.exe" -c "import direct, gltf, simplepbr" >nul 2>&1
if errorlevel 1 goto :install_pip
goto :run

:install_pip
echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if not errorlevel 1 goto :run
where uv >nul 2>&1
if errorlevel 1 goto :install_failed
uv sync --locked --no-dev
if not errorlevel 1 goto :run

:install_failed
echo.
echo [ERROR] Failed to install required packages.
echo.
pause
exit /b 1

:run
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo [ERROR] BIRD STRIKER exited with an error.
    echo.
    pause
    exit /b 1
)
