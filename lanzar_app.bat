@echo off
REM ============================================================
REM lanzar_app.bat  -  Monitor de Ergonomía + Pausas Activas
REM Lanzador inteligente: detecta hardware -> config óptima -> ejecuta app
REM Optimizado para laptops sin GPU dedicada (iGPU Intel/AMD, CPUs antiguas)
REM ============================================================
setlocal enabledelayedexpansion

echo.
echo ============================================================
echo  MONITOR DE ERGONOMIA + PAUSAS ACTIVAS - LANZADOR INTELIGENTE
echo  Detección automática de hardware -> Configuración óptima
echo ============================================================
echo.

REM --- 1. Directorio del repo (donde está este .bat) ---
set "REPO_DIR=%~dp0"
cd /d "%REPO_DIR%"
if errorlevel 1 goto ERR_CD

REM --- 2. Verificar Python en PATH ---
python --version >nul 2>&1
if errorlevel 1 goto ERR_PYTHON

REM --- 3. Detectar capacidades del hardware ---
echo [INFO] Detectando capacidades del sistema...

REM Detectar número de cores lógicos
for /f "tokens=2 delims==" %%A in ('wmic cpu get NumberOfLogicalProcessors /value ^| find "="') do set CPU_CORES=%%A
if "!CPU_CORES!"=="" set CPU_CORES=4

REM Detectar RAM total (GB)
for /f "tokens=2 delims==" %%A in ('wmic computersystem get TotalPhysicalMemory /value ^| find "="') do set RAM_BYTES=%%A
if "!RAM_BYTES!"=="" set RAM_BYTES=8589934592
set /a RAM_GB=!RAM_BYTES! / 1024 / 1024 / 1024

REM Detectar GPU dedicada (NVIDIA/AMD)
set HAS_DEDICATED_GPU=0
wmic path win32_VideoController get name 2>nul | findstr /i "nvidia amd radeon geforce rtx gtx" >nul && set HAS_DEDICATED_GPU=1

echo [INFO] CPU: !CPU_CORES! cores lógicos
echo [INFO] RAM: !RAM_GB! GB
if "!HAS_DEDICATED_GPU!"=="1" (
    echo [INFO] GPU: Dedicada detectada
) else (
    echo [INFO] GPU: Integrada (iGPU) / Sin GPU dedicada
)

REM --- 4. Configuración óptima automática basada en hardware ---
echo.
echo [INFO] Calculando configuración óptima...

REM Determinar preset basado en hardware
if "!HAS_DEDICATED_GPU!"=="1" (
    set PRESET=quality
    set YOLO_INPUT_RES=640x480
    set YOLO_FRAME_SKIP=2
    set YOLO_JPEG_QUALITY=70
    set YOLO_CONF_THRESHOLD=0.5
    set YOLO_FRAME_SKIP_VAL=2
    echo [INFO] GPU dedicada detectada -> Preset: QUALITY (640x480, skip=2)
) else (
    if !CPU_CORES! LEQ 4 (
        if !RAM_GB! LEQ 8 (
            set PRESET=ultrafast
            set YOLO_INPUT_RES=320x240
            set YOLO_FRAME_SKIP=4
            set YOLO_JPEG_QUALITY=50
            set YOLO_CONF_THRESHOLD=0.4
            set YOLO_FRAME_SKIP_VAL=4
            echo [INFO] Hardware limitado detectado -> Preset: ULTRAFAST (320x240, skip=4)
        ) else (
            set PRESET=balanced
            set YOLO_INPUT_RES=480x360
            set YOLO_FRAME_SKIP=3
            set YOLO_JPEG_QUALITY=60
            set YOLO_CONF_THRESHOLD=0.45
            set YOLO_FRAME_SKIP_VAL=3
            echo [INFO] Hardware medio detectado -> Preset: BALANCED (480x360, skip=3)
        )
    ) else (
        if !RAM_GB! LEQ 8 (
            set PRESET=balanced
            set YOLO_INPUT_RES=480x360
            set YOLO_FRAME_SKIP=3
            set YOLO_JPEG_QUALITY=60
            set YOLO_CONF_THRESHOLD=0.45
            set YOLO_FRAME_SKIP_VAL=3
            echo [INFO] CPU decente, RAM limitada -> Preset: BALANCED (480x360, skip=3)
        ) else (
            set PRESET=quality
            set YOLO_INPUT_RES=640x480
            set YOLO_FRAME_SKIP=2
            set YOLO_JPEG_QUALITY=70
            set YOLO_CONF_THRESHOLD=0.5
            set YOLO_FRAME_SKIP_VAL=2
            echo [INFO] CPU potente, buena RAM -> Preset: QUALITY (640x480, skip=2)
        )
    )
)

REM Configurar variables de entorno óptimas
set YOLO_FRAME_SKIP=!YOLO_FRAME_SKIP_VAL!
set YOLO_JPEG_QUALITY=!YOLO_JPEG_QUALITY!
set YOLO_CONF_THRESHOLD=!YOLO_CONF_THRESHOLD!
set YOLO_NUM_THREADS=!CPU_CORES!

REM ONNX Runtime: activar si modelo ONNX existe
if exist "yolo11n-pose_480x384_int8.onnx" (
    set YOLO_USE_ONNXRUNTIME=1
    set YOLO_USE_INT8=1
    echo [INFO] Modelo INT8 detectado -> ONNX Runtime INT8 ACTIVADO (máxima velocidad CPU)
) else if exist "yolo11n-pose_480x384.onnx" (
    set YOLO_USE_ONNXRUNTIME=1
    set YOLO_USE_INT8=0
    echo [INFO] Modelo ONNX detectado -> ONNX Runtime FP32 ACTIVADO
) else (
    set YOLO_USE_ONNXRUNTIME=0
    set YOLO_USE_INT8=0
)

REM Torch compile (PyTorch 2.0+)
set YOLO_TORCH_COMPILE=1
set YOLO_TORCH_COMPILE_MODE=reduce-overhead

REM Exportar variables para el proceso Python
set YOLO_INPUT_RES=!YOLO_INPUT_RES!
set YOLO_FRAME_SKIP=!YOLO_FRAME_SKIP!
set YOLO_JPEG_QUALITY=!YOLO_JPEG_QUALITY!
set YOLO_CONF_THRESHOLD=!YOLO_CONF_THRESHOLD!
set YOLO_NUM_THREADS=!CPU_CORES!
set YOLO_USE_ONNXRUNTIME=!YOLO_USE_ONNXRUNTIME!
set YOLO_USE_INT8=!YOLO_USE_INT8!
set YOLO_TORCH_COMPILE=!YOLO_TORCH_COMPILE!
set YOLO_TORCH_COMPILE_MODE=!YOLO_TORCH_COMPILE_MODE!

echo.
echo [CONFIG] Preset seleccionado: !PRESET!
echo [CONFIG] Resolución: !YOLO_INPUT_RES!
echo [CONFIG] Frame skip: 1/!YOLO_FRAME_SKIP!
echo [CONFIG] JPEG quality: !YOLO_JPEG_QUALITY!
echo [CONFIG] Conf threshold: !YOLO_CONF_THRESHOLD!
echo [CONFIG] Threads: !CPU_CORES!
echo [CONFIG] ONNX Runtime: !YOLO_USE_ONNXRUNTIME! (INT8: !YOLO_USE_INT8!)
echo [CONFIG] Torch compile: !YOLO_TORCH_COMPILE!

REM --- 5. Verificar/Crear entorno virtual ---
echo.
echo [INFO] Verificando entorno virtual...

if exist "venv\python.exe" (
    echo [OK] Entorno virtual existente detectado
    goto CHECK_DEPS
)

echo [INFO] Primera ejecución: creando entorno virtual...
python -m venv venv
if errorlevel 1 goto ERR_VENV
echo [OK] Entorno virtual creado

REM --- 6. Instalar dependencias (CPU-first) ---
echo.
echo [INFO] Instalando PyTorch CPU (optimizado para CPU/iGPU)...
call venv\python.exe -m pip install --upgrade pip >nul
call venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto ERR_TORCH
echo [OK] PyTorch CPU instalado

echo [INFO] Instalando ONNX Runtime (inferencia CPU optimizada)...
call venv\python.exe -m pip install onnxruntime onnx >nul
if errorlevel 1 (
    echo [WARN] ONNX Runtime no instalado (continuando sin él)
) else (
    echo [OK] ONNX Runtime instalado
)

echo [INFO] Instalando dependencias del proyecto...
call venv\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto ERR_REQ
echo [OK] Dependencias instaladas

:CHECK_DEPS
REM Verificar que onnxruntime está disponible si hay modelos ONNX
if exist "yolo11n-pose_480x384_int8.onnx" (
    venv\python.exe -c "import onnxruntime; print('[OK] ONNX Runtime disponible')" 2>nul || (
        echo [WARN] ONNX Runtime no instalado, instalando...
        call venv\python.exe -m pip install onnxruntime onnx >nul
    )
)

REM --- 7. Ejecutar app con configuración óptima ---
echo.
echo ============================================================
echo  INICIANDO APP - Monitor de Ergonomía + Pausas Activas
echo    Preset: !PRESET! | Resolución: !YOLO_INPUT_RES! | Skip: 1/!YOLO_FRAME_SKIP!
echo    ONNX: !YOLO_USE_ONNXRUNTIME! (INT8: !YOLO_USE_INT8!) | Threads: !CPU_CORES!
echo ============================================================
echo.
echo [INFO] Configuración óptima aplicada. Iniciando app...
echo.

call venv\python.exe -u app_pyqt.py
set APP_EXIT=%errorlevel%

if %APP_EXIT% neq 0 goto ERR_APP

goto END_OK

REM ===== Manejo de errores =====
:ERR_CD
echo [ERROR] No se pudo cambiar al directorio del repo.
pause
exit /b 1

:ERR_PYTHON
echo [ERROR] Python no está en el PATH.
echo Instala Python 3.11+ y marca "Add to PATH" en el instalador.
pause
exit /b 1

:ERR_VENV
echo [ERROR] Fallo al crear el entorno virtual (venv).
pause
exit /b 1

:ERR_TORCH
echo [ERROR] Fallo instalando PyTorch CPU.
echo Verifica conexión a internet.
pause
exit /b 1

:ERR_REQ
echo [ERROR] Fallo instalando requirements.txt.
pause
exit /b 1

:ERR_APP
echo [ERROR] La app terminó con código %APP_EXIT%.
echo Revisa los mensajes arriba (cámara en uso, sin detección, etc.)
pause
exit /b 1

:END_OK
echo.
echo ============================================================
echo  APP CERRADA - Configuración óptima aplicada automáticamente
echo ============================================================
pause