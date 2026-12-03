@echo off
REM Lanzador del Monitor de Ergonomía + Pausas Activas
REM Ejecuta la app PyQt6 desde el entorno virtual

cd /d "%~dp0"
call venv\Scripts\activate
python app_pyqt.py

pause