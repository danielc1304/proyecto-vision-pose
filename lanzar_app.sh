#!/bin/bash
# Lanzador del Monitor de Ergonomía + Pausas Activas
# Ejecuta la app PyQt6 usando el python del entorno virtual directamente

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"$SCRIPT_DIR/venv/bin/python" "$SCRIPT_DIR/app_pyqt.py"