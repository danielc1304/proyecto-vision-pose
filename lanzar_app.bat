@echo off
REM Lanzador del Monitor de Ergonomía + Pausas Activas
REM Ejecuta la app PyQt6 usando el python del entorno virtual directamente

cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" "%~dp0app_pyqt.py"

pause