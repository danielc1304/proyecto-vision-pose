"""
Script de limpieza del dataset propio v2 (6 clases).

Uso:
    python src/limpiar_dataset.py

Lee: dataset/captura_int1_v2.csv
Escribe: dataset/keypoints_ergonomia.csv

Limpieza:
- Elimina filas con NaN (fallas de detección YOLO)
- Verifica balance entre clases
- Documenta distribución final
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

DATASET_DIR = Path(__file__).parent.parent / "dataset"
INPUT_FILE = "captura_int1_v2.csv"
OUTPUT_FILE = "keypoints_ergonomia.csv"

CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",
    3: "CUELLO_DER",
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}


def main():
    print("=== LIMPIEZA DE DATASET PROPIO ===\n")

    fpath = DATASET_DIR / INPUT_FILE
    if not fpath.exists():
        print(f"ERROR: No encontrado {fpath}")
        print("Primero ejecuta captura_dataset.py para generar tu CSV")
        return

    df = pd.read_csv(fpath)
    original_len = len(df)
    print(f"✓ {INPUT_FILE}: {original_len} filas")

    # Verificar columnas esperadas
    expected_feats = [f"feat_{i}" for i in range(22)]
    missing = [c for c in expected_feats + ["label"] if c not in df.columns]
    if missing:
        print(f"ERROR: columnas faltantes {missing}")
        return

    # Limpieza: eliminar filas con NaN en features
    feat_cols = [f"feat_{i}" for i in range(22)]
    before_clean = len(df)
    df = df.dropna(subset=feat_cols)
    removed_nan = before_clean - len(df)
    if removed_nan > 0:
        print(f"  Eliminadas {removed_nan} filas con NaN en features")

    # Verificar labels válidos (0-5)
    before_label = len(df)
    df = df[df["label"].isin(list(CLASES.keys()))]
    removed_label = before_label - len(df)
    if removed_label > 0:
        print(f"  Eliminadas {removed_label} filas con label inválido")

    # Verificar valores infinitos
    before_inf = len(df)
    df = df[~np.isinf(df[feat_cols]).any(axis=1)]
    removed_inf = before_inf - len(df)
    if removed_inf > 0:
        print(f"  Eliminadas {removed_inf} filas con valores infinitos")

    print(f"\nFilas finales limpias: {len(df)}")

    # Distribución por clase
    print("\n--- DISTRIBUCIÓN POR CLASE ---")
    for label in sorted(df["label"].unique()):
        count = (df["label"] == label).sum()
        pct = count / len(df) * 100
        print(f"  [{label}] {CLASES[label]}: {count} ({pct:.1f}%)")

    # Balance check
    class_counts = df["label"].value_counts().sort_index()
    min_count = class_counts.min()
    max_count = class_counts.max()
    ratio = max_count / min_count if min_count > 0 else float('inf')
    print(f"\n--- BALANCE ---")
    print(f"  Clase mínima: {min_count} muestras")
    print(f"  Clase máxima: {max_count} muestras")
    print(f"  Ratio max/min: {ratio:.2f}")
    if ratio > 2.0:
        print("  ⚠ ADVERTENCIA: Desbalance > 2x, considerar sobremuestreo/undersampling")

    # Guardar dataset final
    final_df = df[feat_cols + ["label"]]

    output_path = DATASET_DIR / OUTPUT_FILE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"\n✓ Dataset final guardado: {output_path}")
    print(f"  Formato: {len(final_df)} filas × {len(final_df.columns)} columnas (22 features + label)")

    # Resumen para README
    print("\n--- RESUMEN PARA README ---")
    print(f"Total muestras: {len(final_df)}")
    for label in sorted(final_df["label"].unique()):
        count = (final_df["label"] == label).sum()
        print(f"  Clase {label} ({CLASES[label]}): {count}")


if __name__ == "__main__":
    main()