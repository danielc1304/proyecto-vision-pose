"""
Script de fusión de datasets multi-usuario para reentrenamiento.

Uso:
    python src/fusionar_usuarios.py

Lee: dataset/user_*/captura_v2.csv (uno por usuario)
Escribe: dataset/keypoints_ergonomia.csv (dataset consolidado para entrenamiento)

Limpieza:
- Elimina filas con NaN (fallas de detección YOLO)
- Verifica balance entre clases
- Documenta distribución final por usuario y clase
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

DATASET_DIR = Path(__file__).parent.parent / "dataset"
OUTPUT_FILE = "keypoints_ergonomia.csv"

CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",
    3: "CUELLO_DER",
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}


def find_user_datasets() -> list[Path]:
    """Encuentra todos los dataset/user_*/captura_v2.csv"""
    user_dirs = sorted(DATASET_DIR.glob("user_*"))
    csv_files = []
    for user_dir in user_dirs:
        csv_path = user_dir / "captura_v2.csv"
        if csv_path.exists():
            csv_files.append(csv_path)
    return csv_files


def main():
    print("=== FUSIÓN DE DATASETS MULTI-USUARIO ===\n")

    csv_files = find_user_datasets()

    if not csv_files:
        print("ERROR: No se encontraron datasets de usuario en dataset/user_*/captura_v2.csv")
        print("Cada usuario debe ejecutar: python src/captura_dataset_v2.py --user <nombre>")
        return

    print(f"Encontrados {len(csv_files)} dataset(s) de usuario:\n")

    all_dfs = []
    total_original = 0

    # Cargar cada CSV de usuario
    for csv_path in csv_files:
        user_name = csv_path.parent.name  # ej: user_daniel
        df = pd.read_csv(csv_path)
        original_len = len(df)
        total_original += original_len

        # Verificar columnas esperadas
        expected_feats = [f"feat_{i}" for i in range(22)]
        missing = [c for c in expected_feats + ["label"] if c not in df.columns]
        if missing:
            print(f"⚠ {user_name}: columnas faltantes {missing} (se omite)")
            continue

        # Añadir columna de origen para trazabilidad
        df["origen"] = user_name
        all_dfs.append(df)
        print(f"✓ {user_name}: {original_len} filas")

    if not all_dfs:
        print("\nERROR: No se encontraron archivos válidos para fusionar")
        return

    # Concatenar
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal filas combinadas (crudo): {len(combined)}")

    # Limpieza: eliminar filas con NaN en features
    feat_cols = [f"feat_{i}" for i in range(22)]
    before_clean = len(combined)
    combined = combined.dropna(subset=feat_cols)
    removed_nan = before_clean - len(combined)
    if removed_nan > 0:
        print(f"  Eliminadas {removed_nan} filas con NaN en features")

    # Verificar labels válidos (0-5)
    before_label = len(combined)
    combined = combined[combined["label"].isin(list(CLASES.keys()))]
    removed_label = before_label - len(combined)
    if removed_label > 0:
        print(f"  Eliminadas {removed_label} filas con label inválido")

    # Verificar valores infinitos
    before_inf = len(combined)
    combined = combined[~np.isinf(combined[feat_cols]).any(axis=1)]
    removed_inf = before_inf - len(combined)
    if removed_inf > 0:
        print(f"  Eliminadas {removed_inf} filas con valores infinitos")

    print(f"\nFilas finales limpias: {len(combined)}")

    # Distribución por clase
    print("\n--- DISTRIBUCIÓN POR CLASE ---")
    for label in sorted(combined["label"].unique()):
        count = (combined["label"] == label).sum()
        pct = count / len(combined) * 100
        print(f"  [{label}] {CLASES[label]}: {count} ({pct:.1f}%)")

    # Distribución por usuario
    print("\n--- DISTRIBUCIÓN POR USUARIO ---")
    for origen in combined["origen"].unique():
        count = (combined["origen"] == origen).sum()
        print(f"  {origen}: {count}")

    # Matriz usuario × clase
    print("\n--- MATRIZ USUARIO × CLASE ---")
    pivot = combined.pivot_table(index="origen", columns="label", aggfunc="size", fill_value=0)
    pivot.columns = [CLASES[int(c)] for c in pivot.columns]
    print(pivot.to_string())

    # Balance check
    class_counts = combined["label"].value_counts().sort_index()
    min_count = class_counts.min()
    max_count = class_counts.max()
    ratio = max_count / min_count if min_count > 0 else float('inf')
    print(f"\n--- BALANCE ---")
    print(f"  Clase mínima: {min_count} muestras")
    print(f"  Clase máxima: {max_count} muestras")
    print(f"  Ratio max/min: {ratio:.2f}")
    if ratio > 2.0:
        print("  ⚠ ADVERTENCIA: Desbalance > 2x, considerar sobremuestreo/undersampling")

    # Guardar dataset final (sin columna 'origen' para entrenamiento)
    final_df = combined.drop(columns=["origen"])
    # Reordenar: features primero, label al final
    final_df = final_df[feat_cols + ["label"]]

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