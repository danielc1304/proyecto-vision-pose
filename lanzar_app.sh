#!/bin/bash
# Lanzador del Monitor de Ergonomía + Pausas Activas
# Ejecuta la app PyQt6 desde el entorno virtual

cd "$(dirname "$0")"
source venv/bin/activate
python app_pyqt.py