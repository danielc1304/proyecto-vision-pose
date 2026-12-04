@echo off
REM ============================================================
REM capturar_muestras.bat  -  Captura dataset ergonomia (6 clases)
REM Flujo: setup automatico -> captura -> imprime ruta CSV
REM ============================================================
setlocal enabledelayedexpansion

echo.
echo ============================================================
echo  MONITOR DE ERGONOMIA - CAPTURA DE MUESTRAS (6 clases)
echo ============================================================
echo.

REM --- 1. Directorio del repo (donde esta este .bat) ---
set "REPO_DIR=%~dp0"
cd /d "%REPO_DIR%"
if errorlevel 1 goto ERR_CD

REM --- 2. Verificar Python en PATH ---
python --version >nul 2>&1
if errorlevel 1 goto ERR_PYTHON

REM --- 3. Detectar si ya existe venv (tu PC con CUDA) ---
if exist "venv\python.exe" (
    echo [OK] Entorno virtual detectado (asumimos CUDA ya instalado)
    goto RUN_CAPTURE
)

REM --- 4. PC compañera: crear venv e instalar CPU-first ---
echo [INFO] Primera ejecucion: creando entorno virtual...
python -m venv venv
if errorlevel 1 goto ERR_VENV
echo [OK] Entorno virtual creado

echo [INFO] Instalando PyTorch CPU (ligero, funciona en cualquier PC)...
call venv\python.exe -m pip install --upgrade pip >nul
call venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto ERR_TORCH
echo [OK] PyTorch CPU instalado

echo [INFO] Instalando dependencias del proyecto...
call venv\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto ERR_REQ
echo [OK] Dependencias instaladas

:RUN_CAPTURE
REM --- 5. Ejecutar captura (muestra logs en consola) ---
echo.
echo ============================================================
echo  INICIANDO CAPTURA - Controles:
echo    Teclas 0-5  : Iniciar/parar grabacion de esa clase
echo    ESPACIO     : Pausar / Reanudar / Parar actual
echo    Q / ESC     : Salir y guardar CSV
echo ============================================================
echo.

call venv\python.exe -u src\captura_dataset_v2.py
set CAP_EXIT=%errorlevel%

if %CAP_EXIT% neq 0 goto ERR_CAPTURE

REM --- 6. Localizar CSV mas reciente en dataset\ ---
echo.
echo ============================================================
echo  BUSCANDO CSV GENERADO...
echo ============================================================

set "LATEST_CSV="
for /f "delims=" %%f in ('dir /b /o-d dataset\captura_*.csv 2^>nul') do (
    if "!LATEST_CSV!"=="" set "LATEST_CSV=%%f"
)

if "!LATEST_CSV!"=="" (
    echo [WARN] No se encontro ningun CSV en dataset\
    goto END_OK
)

echo [OK] CSV generado: dataset\!LATEST_CSV!
echo.
echo RUTA ABSOLUTA: %REPO_DIR%dataset\!LATEST_CSV!
echo.
echo ENTREGA este archivo a Daniel para reentrenar el modelo.
echo (El entrenamiento combina automaticamente todos los CSV de dataset/)
goto END_OK

REM ===== Manejo de errores =====
:ERR_CD
echo [ERROR] No se pudo cambiar al directorio del repo.
pause
exit /b 1

:ERR_PYTHON
echo [ERROR] Python no esta en el PATH.
echo Instala Python 3.11+ y marca "Add to PATH" en el instalador.
pause
exit /b 1

:ERR_VENV
echo [ERROR] Fallo al crear el entorno virtual (venv).
pause
exit /b 1

:ERR_TORCH
echo [ERROR] Fallo instalando PyTorch CPU.
echo Verifica conexion a internet.
pause
exit /b 1

:ERR_REQ
echo [ERROR] Fallo instalando requirements.txt.
pause
exit /b 1

:ERR_CAPTURE
echo [ERROR] La captura termino con codigo %CAP_EXIT%.
echo Revisa los mensajes arriba (camara en uso, sin deteccion, etc.)
pause
exit /b 1

:END_OK
echo.
echo ============================================================
echo  LISTO
echo ============================================================
pause