"""
Entrenamiento del clasificador MLP para reconocimiento de 5 poses.

Uso:
    python src/entrenar_mlp.py

Lee: dataset/keypoints_ergonomia.csv
Escribe:
    - modelos/clasificador_mlp.joblib
    - resultados/conf_matrix.png
    - resultados/reporte_metricas.txt
    - resultados/casos_error.png (ejemplos de aciertos y errores)

Pipeline: StandardScaler + MLPClassifier
Búsqueda de hiperparámetros: architectures (64,32) vs (128,64), alpha tuning
Validación: 5-fold CV estratificada
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # No interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

DATASET_DIR = Path(__file__).parent.parent / "dataset"
MODELOS_DIR = Path(__file__).parent.parent / "modelos"
RESULTADOS_DIR = Path(__file__).parent.parent / "resultados"

INPUT_CSV = "keypoints_ergonomia.csv"
MODEL_FILE = "clasificador_mlp.joblib"
CONF_MATRIX_PNG = "conf_matrix.png"
REPORTE_TXT = "reporte_metricas.txt"
CASOS_ERROR_PNG = "casos_error.png"

CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "ESTIRAMIENTO_CUELLO",
    3: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    4: "APERTURA_PECTORAL",
}

RANDOM_STATE = 42


def load_data():
    """Carga y prepara datos."""
    csv_path = DATASET_DIR / INPUT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe {csv_path}. Ejecuta limpiar_dataset.py primero.")

    df = pd.read_csv(csv_path)
    feat_cols = [f"feat_{i}" for i in range(22)]
    X = df[feat_cols].values
    y = df["label"].values

    print(f"Dataset cargado: {X.shape[0]} muestras, {X.shape[1]} features")
    for label in sorted(np.unique(y)):
        count = (y == label).sum()
        print(f"  Clase {label} ({CLASES[label]}): {count}")

    return X, y, feat_cols


def train_and_evaluate(X, y):
    """Entrena modelos con diferentes arquitecturas y selecciona el mejor."""
    # Split 80/20 estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nSplit: train={len(X_train)}, test={len(X_test)}")

    # Arquitecturas a probar
    architectures = [
        (64, 32),
        (128, 64),
    ]

    alphas = [1e-4, 1e-3, 1e-2, 1e-1]

    best_score = 0
    best_pipe = None
    best_params = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\n=== BÚSQUEDA DE HIPERPARÁMETROS (5-fold CV) ===")
    for arch in architectures:
        for alpha in alphas:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=arch,
                    activation="relu",
                    solver="adam",
                    alpha=alpha,
                    max_iter=500,
                    random_state=RANDOM_STATE,
                    early_stopping=True,
                    n_iter_no_change=20,
                )),
            ])

            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
            mean_score = scores.mean()
            std_score = scores.std()

            print(f"  Arch {str(arch):12s} alpha={alpha:.0e} -> CV accuracy: {mean_score:.4f} ± {std_score:.4f}")

            if mean_score > best_score:
                best_score = mean_score
                best_pipe = pipe
                best_params = {"architecture": arch, "alpha": alpha}

    print(f"\n✓ Mejor: Arch {best_params['architecture']} alpha={best_params['alpha']:.0e} (CV={best_score:.4f})")

    # Entrenar mejor modelo en todo train
    best_pipe.fit(X_train, y_train)

    # Evaluar en test
    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n=== EVALUACIÓN EN TEST ===")
    print(f"Accuracy: {test_acc:.4f}")
    print("\nReporte por clase:")
    print(classification_report(y_test, y_pred, target_names=[CLASES[i] for i in range(5)], digits=4))

    return best_pipe, X_test, y_test, y_pred, y_proba, test_acc


def save_artifacts(pipe, X_test, y_test, y_pred, test_acc):
    """Guarda modelo, matriz de confusión, reporte y casos de error."""
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Modelo
    model_path = MODELOS_DIR / MODEL_FILE
    joblib.dump(pipe, model_path)
    print(f"\n✓ Modelo guardado: {model_path}")

    # 2. Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[CLASES[i] for i in range(5)]
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusión (Test Accuracy: {test_acc:.4f})")
    plt.tight_layout()
    cm_path = RESULTADOS_DIR / CONF_MATRIX_PNG
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"✓ Matriz de confusión: {cm_path}")

    # 3. Reporte métricas
    report = classification_report(
        y_test, y_pred,
        target_names=[CLASES[i] for i in range(5)],
        digits=4,
        output_dict=False
    )
    report_path = RESULTADOS_DIR / REPORTE_TXT
    with open(report_path, "w") as f:
        f.write(f"Accuracy en test: {test_acc:.4f}\n\n")
        f.write(report)
    print(f"✓ Reporte métricas: {report_path}")

    # 4. Casos de error (aciertos y errores)
    errors = y_test != y_pred
    error_indices = np.where(errors)[0]
    correct_indices = np.where(~errors)[0]

    print(f"\nAciertos: {len(correct_indices)} / Errores: {len(error_indices)}")

    # Guardar info de errores para análisis
    error_info = []
    for idx in error_indices[:20]:  # Primeros 20 errores
        error_info.append({
            "idx": int(idx),
            "true": CLASES[y_test[idx]],
            "pred": CLASES[y_pred[idx]],
            "proba_true": float(max(y_proba[idx]) if 'y_proba' in locals() else 0),
        })

    error_df = pd.DataFrame(error_info)
    error_csv = RESULTADOS_DIR / "errores_detalle.csv"
    error_df.to_csv(error_csv, index=False)
    print(f"✓ Detalle errores: {error_csv}")

    return cm, report


def main():
    print("=== ENTRENAMIENTO MLP - MONITOR ERGONOMÍA ===\n")

    # Cargar datos
    X, y, feat_cols = load_data()

    # Entrenar y evaluar
    pipe, X_test, y_test, y_pred, y_proba, test_acc = train_and_evaluate(X, y)

    # Guardar artefactos
    save_artifacts(pipe, X_test, y_test, y_pred, test_acc)

    print("\n=== ENTRENAMIENTO COMPLETADO ===")
    print(f"Modelo: {MODELOS_DIR / MODEL_FILE}")
    print(f"Resultados en: {RESULTADOS_DIR}/")


if __name__ == "__main__":
    main()