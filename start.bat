@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHON_CMD=py -3.13
%PYTHON_CMD% --version >nul 2>nul
if errorlevel 1 set PYTHON_CMD=python
%PYTHON_CMD% -c "import cv2, numpy, PIL" >nul 2>nul
if errorlevel 1 (
    echo Установка библиотек распознавания...
    %PYTHON_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Не удалось установить библиотеки. Проверь Python и подключение к интернету.
        pause
        exit /b 1
    )
)
%PYTHON_CMD% -c "import mss" >nul 2>nul
if errorlevel 1 (
    echo Установка быстрого модуля захвата экрана MSS...
    %PYTHON_CMD% -m pip install "mss>=10.0"
    if errorlevel 1 echo MSS недоступен. Будет использован резервный захват Pillow.
)
%PYTHON_CMD% main.py
if errorlevel 1 pause
