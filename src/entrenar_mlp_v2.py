"""
Script de reentrenamiento con Data Augmentation para 6 clases.

Combina AUTOMÁTICAMENTE todos los CSV que haya en dataset/ (cualquier nombre,
cualquier subcarpeta), los limpia, hace augmentation y entrena el modelo.
No es necesario ejecutar fusionar_usuarios.py antes.

Estrategia de augmentación sobre keypoints normalizados (22 features):
1. Ruido gaussiano - simula variabilidad de detección
2. Rotación ligera - simula inclinación cabeza/cuerpo
3. Escalado - simula distancia cámara
4. Espejado horizontal - para simetría izquierda/derecha (cuello, brazos)
5. Interpolación entre muestras - mixup simple
"""

import sys
from pathlib import Path

# Evitar UnicodeEncodeError con caracteres como '✓' en consolas Windows (cp1252/cp850)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

DATASET_DIR = Path(__file__).parent.parent / "dataset"
MODELOS_DIR = Path(__file__).parent.parent / "modelos"
RESULTADOS_DIR = Path(__file__).parent.parent / "resultados"

# El entrenamiento combina TODOS los CSV que haya en dataset/ (cualquier nombre).
# Se excluye el consolidado generado por fusionar_usuarios.py para no duplicar muestras.
CONSOLIDADO_EXCLUIDO = "keypoints_ergonomia.csv"
MODEL_FILE = "clasificador_mlp_v2.joblib"
CONF_MATRIX_PNG = "conf_matrix_v2.png"
REPORTE_TXT = "reporte_metricas_v2.txt"

FEAT_COLS = [f"feat_{i}" for i in range(22)]
REQUIRED_COLS = FEAT_COLS + ["label"]

CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",
    3: "CUELLO_DER",
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}

RANDOM_STATE = 42


# ============================================================
# DATA AUGMENTATION
# ============================================================
def augment_keypoints(X, y, n_augment=3, noise_std=0.02, rotate_max_deg=5, scale_range=0.1):
    """
    Augmenta dataset de keypoints normalizados (22 features = 11 keypoints x,y).
    
    Args:
        X: (N, 22) features normalizadas
        y: (N,) labels
        n_augment: cuántas copias augmentadas por muestra original
        noise_std: desviación estándar ruido gaussiano
        rotate_max_deg: rotación máxima en grados
        scale_range: rango de escalado relativo (±scale_range)
    
    Returns:
        X_aug, y_aug
    """
    X = X.reshape(-1, 11, 2)  # (N, 11, 2)
    N = len(y)
    
    # Pares de keypoints simétricos para espejado: (índice_izq, índice_der)
    # 0: nariz, 1: oreja_izq, 2: oreja_der, 3: hombro_izq, 4: hombro_der,
    # 5: codo_izq, 6: codo_der, 7: muñeca_izq, 8: muñeca_der, 
    # 9: cadera_izq, 10: cadera_der
    swap_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
    
    # Clases que cambian con espejado horizontal
    mirror_label_map = {2: 3, 3: 2}  # CUELLO_IZQ <-> CUELLO_DER
    
    X_aug_list = []
    y_aug_list = []
    
    # Agregar datos originales
    X_aug_list.append(X.reshape(-1, 22))
    y_aug_list.append(y)
    
    for _ in range(n_augment):
        X_copy = X.copy()
        
        # 1. Ruido gaussiano
        noise = np.random.normal(0, noise_std, X_copy.shape)
        X_copy += noise
        
        # 2. Rotación ligera
        angle = np.random.uniform(-rotate_max_deg, rotate_max_deg) * np.pi / 180
        c, s = np.cos(angle), np.sin(angle)
        rot_matrix = np.array([[c, -s], [s, c]])
        X_copy = X_copy @ rot_matrix.T
        
        # 3. Escalado
        scale = np.random.uniform(1 - scale_range, 1 + scale_range)
        X_copy *= scale
        
        # 4. Espejado horizontal (50% de las muestras) - EXCLUIR clases de cuello (2, 3)
        # El mirroring cambia cuello IZQ <-> DER, lo que confunde al modelo
        # Solo aplicar mirroring a clases simétricas: 0, 1, 4, 5
        mirrorable_mask = ~np.isin(y, [2, 3])  # True para clases que SÍ se pueden espejar
        mirror_mask = (np.random.random(N) < 0.5) & mirrorable_mask
        
        if np.any(mirror_mask):
            X_mirror = X_copy[mirror_mask].copy()
            
            # Swap keypoints simétricos
            for i, j in swap_pairs:
                X_mirror[:, [i, j]] = X_mirror[:, [j, i]]
            
            # Invertir coordenada x
            X_mirror[:, :, 0] *= -1
            
            X_copy[mirror_mask] = X_mirror
            
            # Ajustar labels para clases que cambian con espejo (solo 0,1,4,5 se mantienen, 2<->3 no aplica)
            y_mirror = y[mirror_mask].copy()
            for old, new in mirror_label_map.items():
                y_mirror[y_mirror == old] = new
            
            # Agregar versión espejada como muestra adicional
            X_aug_list.append(X_mirror.reshape(-1, 22))
            y_aug_list.append(y_mirror)
        
        # Agregar versión no espejada (o con ruido/rotación/escala)
        X_aug_list.append(X_copy.reshape(-1, 22))
        y_aug_list.append(y)
    
    X_aug = np.vstack(X_aug_list)
    y_aug = np.hstack(y_aug_list)
    
    print(f"Augmentación: {len(y)} -> {len(y_aug)} muestras ({len(y_aug)/len(y):.1f}x)")
    return X_aug, y_aug


# ============================================================
# ENTRENAMIENTO
# ============================================================
def find_dataset_csvs() -> list[Path]:
    """Busca TODOS los CSV en dataset/ (cualquier nombre, cualquier subcarpeta).

    Excluye el consolidado keypoints_ergonomia.csv para no duplicar muestras
    si alguien ya ejecutó fusionar_usuarios.py.
    """
    if not DATASET_DIR.exists():
        return []
    csvs = sorted(DATASET_DIR.rglob("*.csv"))
    return [p for p in csvs if p.name != CONSOLIDADO_EXCLUIDO]


def load_data():
    csv_files = find_dataset_csvs()
    if not csv_files:
        raise FileNotFoundError(
            f"No hay CSVs en {DATASET_DIR}. "
            "Coloca ahí los captures (cualquier nombre) o ejecuta captura_dataset_v2.py."
        )

    dfs = []
    print(f"CSVs encontrados en dataset/: {len(csv_files)}")
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"  [OMITIDO] {csv_path.name}: no se pudo leer ({exc})")
            continue
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            print(f"  [OMITIDO] {csv_path.name}: faltan columnas {missing}")
            continue
        rel = csv_path.relative_to(DATASET_DIR)
        print(f"  [OK] {rel}: {len(df)} filas")
        dfs.append(df[REQUIRED_COLS])

    if not dfs:
        raise FileNotFoundError(
            "Ningún CSV de dataset/ tiene el formato esperado (feat_0..feat_21 + label)."
        )

    df = pd.concat(dfs, ignore_index=True)
    before = len(df)

    # Limpieza: NaN, infinitos y labels inválidos
    df = df.dropna(subset=FEAT_COLS)
    df = df[~np.isinf(df[FEAT_COLS]).any(axis=1)]
    df = df[df["label"].isin(CLASES.keys())]
    removed = before - len(df)
    if removed:
        print(f"  Limpieza: eliminadas {removed} filas (NaN/inf/label inválido)")

    X = df[FEAT_COLS].values
    y = df["label"].astype(int).values

    print(f"\nDataset combinado: {X.shape[0]} muestras, {X.shape[1]} features")
    for label in sorted(np.unique(y)):
        count = (y == label).sum()
        print(f"  Clase {label} ({CLASES[label]}): {count}")

    return X, y, FEAT_COLS


def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nSplit: train={len(X_train)}, test={len(X_test)}")

    # Data Augmentation SOLO en train
    print("\nAplicando data augmentation en train...")
    X_train_aug, y_train_aug = augment_keypoints(
        X_train, y_train, 
        n_augment=4,      # 4 copias augmentadas = 5x total
        noise_std=0.015,
        rotate_max_deg=3,
        scale_range=0.08
    )

    architectures = [
        (64, 32),
        (128, 64),
        (128, 64, 32),
    ]
    alphas = [1e-4, 1e-3, 1e-2, 1e-1]

    best_score = 0
    best_pipe = None
    best_params = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\n=== BÚSQUEDA HIPERPARÁMETROS (5-fold CV) ===")
    for arch in architectures:
        for alpha in alphas:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=arch,
                    activation="relu",
                    solver="adam",
                    alpha=alpha,
                    max_iter=800,
                    random_state=RANDOM_STATE,
                    early_stopping=True,
                    n_iter_no_change=30,
                )),
            ])

            scores = cross_val_score(pipe, X_train_aug, y_train_aug, cv=cv, scoring="accuracy", n_jobs=-1)
            mean_score = scores.mean()
            std_score = scores.std()

            print(f"  Arch {str(arch):15s} alpha={alpha:.0e} -> CV accuracy: {mean_score:.4f} ± {std_score:.4f}")

            if mean_score > best_score:
                best_score = mean_score
                best_pipe = pipe
                best_params = {"architecture": arch, "alpha": alpha}

    print(f"\n✓ Mejor: Arch {best_params['architecture']} alpha={best_params['alpha']:.0e} (CV={best_score:.4f})")

    best_pipe.fit(X_train_aug, y_train_aug)

    # Evaluar en test ORIGINAL (sin augmentar)
    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n=== EVALUACIÓN EN TEST (original, sin augmentar) ===")
    print(f"Accuracy: {test_acc:.4f}")
    print("\nReporte por clase:")
    print(classification_report(y_test, y_pred, target_names=[CLASES[i] for i in range(6)], digits=4))

    return best_pipe, X_test, y_test, y_pred, y_proba, test_acc


def save_artifacts(pipe, X_test, y_test, y_pred, test_acc):
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    # Modelo
    model_path = MODELOS_DIR / MODEL_FILE
    joblib.dump(pipe, model_path)
    print(f"\n✓ Modelo guardado: {model_path}")

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[CLASES[i] for i in range(6)]
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusión v2 (Test Accuracy: {test_acc:.4f})")
    plt.tight_layout()
    cm_path = RESULTADOS_DIR / CONF_MATRIX_PNG
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"✓ Matriz de confusión: {cm_path}")

    # Reporte métricas
    report = classification_report(
        y_test, y_pred,
        target_names=[CLASES[i] for i in range(6)],
        digits=4,
        output_dict=False
    )
    report_path = RESULTADOS_DIR / REPORTE_TXT
    with open(report_path, "w") as f:
        f.write(f"Accuracy en test: {test_acc:.4f}\n\n")
        f.write(report)
    print(f"✓ Reporte métricas: {report_path}")

    # Distribución de clases en test
    print("\nDistribución test:")
    for label in sorted(np.unique(y_test)):
        count = (y_test == label).sum()
        print(f"  {CLASES[label]}: {count}")


def main():
    print("=== REENTRENAMIENTO v2 - 6 CLASES + DATA AUGMENTATION ===\n")

    X, y, feat_cols = load_data()
    pipe, X_test, y_test, y_pred, y_proba, test_acc = train_and_evaluate(X, y)
    save_artifacts(pipe, X_test, y_test, y_pred, test_acc)

    print("\n=== REENTRENAMIENTO COMPLETADO ===")
    print(f"Modelo: {MODELOS_DIR / MODEL_FILE}")
    print(f"Resultados en: {RESULTADOS_DIR}/")


if __name__ == "__main__":
    main()