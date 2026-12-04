@echo off
REM =====================================================================
REM Script de configuración y captura de dataset - Monitor de Ergonomía
REM Para: Colaboradores que aportan muestras al dataset
REM Uso: Doble clic en este archivo .bat (después de clonar el repo)
REM =====================================================================

setlocal enabledelayedexpansion

echo.
echo =====================================================================
echo  MONITOR DE ERGONOMÍA - CONFIGURACIÓN Y CAPTURA DE DATASET
echo  Colaboradores: Contribuyentes al dataset multi-usuario
echo =====================================================================
echo.

REM 1. Verificar que estamos en la carpeta del repo
set REPO_DIR=%~dp0
cd /d "%REPO_DIR%"

echo [OK] Repositorio detectado.
echo.

REM 2. Verificar/Crear entorno virtual
if not exist "venv" (
    echo [INFO] Creando entorno virtual (venv)...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        echo [ERROR] Asegúrate de tener Python 3.11 instalado y en el PATH.
        pause
        exit /b 1
    )
    echo [OK] Entorno virtual creado.
) else (
    echo [OK] Entorno virtual ya existe.
)

echo.

REM 3. Instalar dependencias
echo [INFO] Instalando dependencias (puede tardar 1-2 minutos)...
call venv\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Falló la instalación de dependencias base.
    pause
    exit /b 1
)
echo [OK] Dependencias base instaladas.

echo.

REM 4. Instalar PyTorch (CPU por defecto, compatible con cualquier PC)
echo [INFO] Instalando PyTorch (version CPU - funciona en cualquier PC sin GPU NVIDIA)...
call venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [ADVERTENCIA] Falló la instalación de PyTorch CPU.
    echo [ADVERTENCIA] La app funcionara pero mas lento.
) else (
    echo [OK] PyTorch CPU instalado (funciona en cualquier hardware).
)

echo.
echo =====================================================================
echo  CAPTURA DE DATASET - 6 CLASES, 60 MUESTRAS CADA UNA
echo =====================================================================
echo.
echo Clases a capturar:
echo   [0] POSTURA_ERGUIDA        - Espalda recta, cabeza centrada
echo   [1] POSTURA_ENCORVADA      - Cabeza adelantada, hombros caidos
echo   [2] CUELLO_IZQ             - Inclinar cabeza hacia hombro IZQUIERDO
echo   [3] CUELLO_DER             - Inclinar cabeza hacia hombro DERECHO
echo   [4] ESTIRAMIENTO_BRAZOS_ARRIBA - Brazos extendidos verticalmente
echo   [5] APERTURA_PECTORAL      - Manos detras nuca, codos abiertos
echo.
echo Meta: 60 muestras por clase = 360 totales (aprox. 5-10 min)
echo.

REM 5. Pedir nombre de usuario
set /p USER_NAME="Escribe tu nombre de usuario (ej: jenny, isabella, daniel): "

if "!USER_NAME!"=="" (
    echo [ERROR] Nombre de usuario vacio. Intenta de nuevo.
    pause
    exit /b 1
)

REM Normalizar a minusculas
for %%a in ("!USER_NAME!") do set USER_NAME=%%~na
echo.
echo [INFO] Usuario: !USER_NAME!
echo [INFO] Se guardara en: dataset/user_!USER_NAME!/captura_v2.csv
echo.

echo CONTROLES DE CAPTURA:
echo   - Teclas 0-5: Iniciar/parar grabacion de esa clase
echo   - ESPACIO: Pausar/Reanudar / Parar grabacion actual
echo   - Q / ESC: Salir y guardar CSV
echo   - Countdown de 3 segundos antes de cada grabacion
echo.
echo Presiona ENTER para iniciar la captura...
pause >nul

REM 6. Ejecutar captura
echo.
echo [INFO] Iniciando captura de dataset para !USER_NAME!...
echo.
REM Ejecutar captura mostrando salida de consola
venv\python.exe -u src\captura_dataset_v2.py --user !USER_NAME!

if errorlevel 1 (
    echo.
    echo [ERROR] La captura fallo o fue cancelada (codigo %errorlevel%).
    echo [INFO] Revisa los mensajes arriba para ver que paso.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo  CAPTURA COMPLETADA - PREPARANDO PARA SUBIR CAMBIOS
echo =====================================================================
echo.

REM 7. Verificar que se genero el archivo
set USER_CSV=dataset\user_!USER_NAME!\captura_v2.csv
if not exist "!USER_CSV!" (
    echo [ERROR] No se encontro el archivo generado: !USER_CSV!
    pause
    exit /b 1
)

echo [OK] Archivo generado: !USER_CSV!

REM 8. Configurar Git (si no esta configurado)
echo.
echo [INFO] Configurando Git...
git config user.name "!USER_NAME!" 2>nul
git config user.email "!USER_NAME!@uao.edu.co" 2>nul

REM 9. Crear rama, commit y push
set BRANCH_NAME=dataset-!USER_NAME!-%date:~-4,4%%date:~-7,2%%date:~-10,2%-%time:~0,2%%time:~3,2%
set BRANCH_NAME=!BRANCH_NAME: =0!

echo [INFO] Creando rama: !BRANCH_NAME!
git checkout -b !BRANCH_NAME!
if errorlevel 1 (
    echo [ERROR] No se pudo crear la rama. ¿Ya existe?
    pause
    exit /b 1
)

echo [INFO] Agregando archivos...
git add "!USER_CSV!"

echo [INFO] Haciendo commit...
git commit -m "dataset: agregar muestras !USER_NAME! (360 muestras, 6 clases)"
if errorlevel 1 (
    echo [ERROR] No se pudo hacer commit. ¿Hay cambios?
    pause
    exit /b 1
)

echo [INFO] Subiendo rama a GitHub...
git push origin !BRANCH_NAME!
if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo hacer push.
    echo [ERROR] Posibles causas:
    echo [ERROR]   - No tienes permisos de escritura en el repo (normal)
    echo [ERROR]   - Necesitas autenticarte con GitHub (token/SSH)
    echo.
    echo [INFO] Tu rama esta creada localmente: !BRANCH_NAME!
    echo [INFO] Puedes intentar manualmente:
    echo [INFO]   git push origin !BRANCH_NAME!
    echo.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo  EXITO! TUS DATOS HAN SIDO SUBIDOS
echo =====================================================================
echo.
echo Rama creada: !BRANCH_NAME!
echo Archivo: !USER_CSV!
echo.
echo PROXIMO PASO: CREAR PULL REQUEST
echo 1. Abre en tu navegador: https://github.com/danielc1304/proyecto-vision-pose
echo 2. Veras un banner amarillo: "!BRANCH_NAME! had recent pushes"
echo 3. Haz clic en "Compare & pull request"
echo 4. Titulo: "Dataset: agregar muestras !USER_NAME!"
echo 5. Descripcion: "Mis 360 muestras (60/clase) para reentrenamiento multi-usuario"
echo 6. Haz clic en "Create pull request"
echo.
echo Daniel (integrante 1) revisara el PR, hara merge, fusionara datasets
echo y reentrenara el modelo.
echo.
echo ¡Gracias por tu contribucion!
echo =====================================================================
pause