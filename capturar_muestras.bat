@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title Captura de muestras - Monitor de Ergonomia

echo.
echo ============================================================
echo  CAPTURA DE MUESTRAS - MONITOR DE ERGONOMIA
echo  6 clases, 60 muestras por clase (360 en total)
echo ============================================================
echo.

REM 1. Verificar/crear entorno virtual la primera vez
if not exist "venv\python.exe" (
    echo [INFO] Creando entorno virtual (venv)...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el venv. Instala Python 3.11 y vuelve a intentarlo.
        pause
        exit /b 1
    )
    echo [INFO] Instalando dependencias (puede tardar varios minutos)...
    venv\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Fallo la instalacion de dependencias.
        pause
        exit /b 1
    )
    venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

REM 2. Pedir nombre de usuario
set /p USER_NAME="Escribe tu nombre (ej: jenny, isabella): "
if "!USER_NAME!"=="" (
    echo [ERROR] Nombre vacio. Ejecuta de nuevo el script.
    pause
    exit /b 1
)

REM 3. Ejecutar la captura
echo.
echo [INFO] Iniciando captura para: !USER_NAME!
echo.
venv\python.exe -u src\captura_dataset_v2.py --user !USER_NAME!

REM 4. Indicarle donde quedo su CSV
set "CSV_PATH=%~dp0dataset\user_!USER_NAME!\captura_v2.csv"
echo.
if exist "!CSV_PATH!" (
    echo ============================================================
    echo  CAPTURA FINALIZADA
    echo.
    echo  Tu CSV queda guardado en:
    echo  !CSV_PATH!
    echo.
    echo  ENVIA ese archivo a Daniel (por correo/WhatsApp/Teams).
    echo  El fusionara con los de todos y reentrenara el modelo.
    echo ============================================================
) else (
    echo ============================================================
    echo  ATENCION: no se encontro el CSV en:
    echo  !CSV_PATH!
    echo  Puede que la captura se haya cancelado o no se grabaran
    echo  muestras. Vuelve a ejecutar este script si es necesario.
    echo ============================================================
)
echo.
pause