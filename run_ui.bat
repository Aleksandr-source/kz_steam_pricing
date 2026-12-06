@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

cd /d "%~dp0"

set "PYTHON_EXE="

if exist "..\WinPython\python\python.exe" (
    set "PYTHON_EXE=..\WinPython\python\python.exe"
    echo [INFO] Используется портативный WinPython: !PYTHON_EXE!
) else if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
    echo [INFO] Используется локальное окружение: !PYTHON_EXE!
) else (
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        set "PYTHON_EXE=python"
        echo [INFO] Используется системный Python: !PYTHON_EXE!
    )
)

if "%PYTHON_EXE%"=="" (
    echo [ERROR] Интерпретатор Python не найден.
    echo Проверены пути:
    echo   1. ..\WinPython\python\python.exe
    echo   2. .venv\Scripts\python.exe
    echo   3. системный python в PATH
    pause
    exit /b 1
)

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
echo [INFO] Запуск KZ Steam Pricing AI (Streamlit)...
"%PYTHON_EXE%" -m streamlit run app.py

if errorlevel 1 (
    echo [ERROR] Приложение завершилось с ошибкой (код %errorlevel%).
    pause
)

endlocal
