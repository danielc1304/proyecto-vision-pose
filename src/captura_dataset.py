"""
Script interactivo de captura de dataset para Monitor de Ergonomía.

Uso:
    python src/captura_dataset.py

Controles:
    Teclas 0-4: Grabar muestra de la clase correspondiente (mantener presionada)
    ESPACIO:    Pausar/Reanudar captura
    Q / ESC:    Salir y guardar CSV

Clases:
    0: POSTURA_ERGUIDA        - Espalda recta, cabeza centrada, brazos abajo
    1: POSTURA_ENCORVADA      - Cabeza adelantada, hombros caídos
    2: ESTIRAMIENTO_CUELLO    - Inclinación lateral cabeza → hombro (izq Y der)
    3: ESTIRAMIENTO_BRAZOS_ARRIBA - Ambos brazos verticales arriba
    4: APERTURA_PECTORAL      - Manos detrás nuca, codos abiertos

Guarda: dataset/captura_int1.csv (cambia el nombre si eres otro integrante)
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Añadir src al path para importar utils_pose
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))
from utils_pose import extract_and_normalize, draw_skeleton, get_pose_model

# Configuración
CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "ESTIRAMIENTO_CUELLO",
    3: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    4: "APERTURA_PECTORAL",
}

COLORS = {
    0: (0, 255, 0),      # Verde
    1: (0, 0, 255),      # Rojo
    2: (255, 255, 0),    # Cian
    3: (255, 0, 255),    # Magenta
    4: (0, 255, 255),    # Amarillo
}

OUTPUT_CSV = Path(__file__).parent.parent / "dataset" / "captura_int1.csv"
TARGET_PER_CLASS = 50
CONF_THRESHOLD = 0.5


def main():
    # Inicializar modelo YOLO (carga una vez)
    print("Cargando YOLO Pose...")
    get_pose_model()
    print("Modelo listo.")

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la webcam")
        return

    # Ventana
    cv2.namedWindow("Captura Dataset", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Captura Dataset", 960, 720)

    # Buffer de muestras
    samples = []  # lista de dicts: {feat_0..feat_21, label}
    class_counts = {k: 0 for k in CLASES.keys()}
    recording_class = None
    paused = False

    print("\n=== CONTROLES ===")
    for k, v in CLASES.items():
        print(f"  [{k}] {v}")
    print("  [ESPACIO] Pausar/Reanudar")
    print("  [Q/ESC]   Salir y guardar")
    print(f"\nMeta: {TARGET_PER_CLASS} muestras por clase ({TARGET_PER_CLASS * 5} total)")
    print(f"Salida: {OUTPUT_CSV}\n")

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    continue

                # Extraer keypoints normalizados
                feats = extract_and_normalize(frame, conf_threshold=CONF_THRESHOLD)

                # Dibujar esqueleto si hay detección
                display_frame = frame.copy()
                if feats is not None:
                    kpts_xy = feats.reshape(11, 2)
                    display_frame = draw_skeleton(display_frame, kpts_xy)

                # UI: contadores por clase
                y0 = 30
                for k, name in CLASES.items():
                    count = class_counts[k]
                    color = COLORS[k]
                    text = f"[{k}] {name}: {count}/{TARGET_PER_CLASS}"
                    cv2.putText(display_frame, text, (10, y0),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    y0 += 25

                # Indicador de clase grabando
                if recording_class is not None:
                    name = CLASES[recording_class]
                    color = COLORS[recording_class]
                    cv2.putText(display_frame, f"GRABANDO: {name}", (10, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    # Barra de progreso
                    prog = class_counts[recording_class] / TARGET_PER_CLASS
                    bar_w = int(300 * prog)
                    cv2.rectangle(display_frame, (10, 190), (10 + 300, 210), (100, 100, 100), -1)
                    cv2.rectangle(display_frame, (10, 190), (10 + bar_w, 210), color, -1)

                # Pausa
                if paused:
                    cv2.putText(display_frame, "PAUSADO - ESPACIO para continuar", (10, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow("Captura Dataset", display_frame)

                # Guardar muestra si se está grabando y hay detección
                if recording_class is not None and feats is not None:
                    sample = {f"feat_{i}": feats[i] for i in range(22)}
                    sample["label"] = recording_class
                    samples.append(sample)
                    class_counts[recording_class] += 1

                    # Auto-detener al alcanzar target
                    if class_counts[recording_class] >= TARGET_PER_CLASS:
                        print(f"  -> Clase {recording_class} ({CLASES[recording_class]}) completa: {TARGET_PER_CLASS} muestras")
                        recording_class = None

            # Teclas
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):  # Q o ESC
                break

            elif key == ord(' '):  # ESPACIO
                paused = not paused
                print(f"{'Pausado' if paused else 'Reanudado'}")

            elif key in [ord(str(k)) for k in CLASES.keys()]:
                cls = int(chr(key))
                if class_counts[cls] >= TARGET_PER_CLASS:
                    print(f"  Clase {cls} ya completa ({TARGET_PER_CLASS}). Elige otra.")
                else:
                    recording_class = cls
                    print(f"  >> Grabando clase {cls}: {CLASES[cls]} (mantén la tecla)")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Guardar CSV
    if samples:
        df = pd.DataFrame(samples)
        # Reordenar: features primero, label al final
        feat_cols = [f"feat_{i}" for i in range(22)]
        df = df[feat_cols + ["label"]]
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n✓ Guardado: {OUTPUT_CSV}")
        print(f"  Total muestras: {len(df)}")
        for k, v in CLASES.items():
            cnt = class_counts[k]
            print(f"  [{k}] {v}: {cnt}")
    else:
        print("\nNo se grabaron muestras.")


if __name__ == "__main__":
    main()