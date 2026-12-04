"""
Script de captura de dataset - 6 clases con cuello IZQ/DER separado.

Uso:
    python src/captura_dataset_v2.py

Cada corrida genera un CSV nuevo e unico en dataset/:
    dataset/captura_<YYYYMMDD_HHMMSS>.csv
Correr varias veces acumula varios CSV sin sobreescribir ninguno.
Al terminar, enviar el CSV a Daniel para que combine todos y entrene.

Clases (6 total):
    0: POSTURA_ERGUIDA
    1: POSTURA_ENCORVADA
    2: CUELLO_IZQ          (inclinar cabeza hacia hombro izquierdo)
    3: CUELLO_DER          (inclinar cabeza hacia hombro derecho)
    4: ESTIRAMIENTO_BRAZOS_ARRIBA
    5: APERTURA_PECTORAL

Controles:
    Teclas 0-5: Toggle grabación (presionar una vez = iniciar, otra = parar)
    ESPACIO:    Pausar/Reanudar / Parar grabación
    Q / ESC:    Salir y guardar CSV
"""

import sys
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))
from utils_pose import extract_and_normalize, draw_skeleton, get_pose_model

CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",
    3: "CUELLO_DER",
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}

COLORS = {
    0: (0, 255, 0), 1: (0, 0, 255), 2: (255, 255, 0), 3: (255, 136, 0),
    4: (255, 0, 255), 5: (0, 255, 255),
}

TARGET_PER_CLASS = 60
CONF_THRESHOLD = 0.5
COUNTDOWN_SECONDS = 3


def get_output_path() -> Path:
    """Ruta de salida unica por corrida: dataset/captura_<YYYYMMDD_HHMMSS>.csv.
    Si ya existe (re-corrida en el mismo segundo), agrega sufijo _2, _3, ..."""
    base = Path(__file__).parent.parent / "dataset"
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = base / f"captura_{timestamp}.csv"
    suffix = 2
    while path.exists():
        path = base / f"captura_{timestamp}_{suffix}.csv"
        suffix += 1
    return path


def open_camera():
    """Abre la cámara probando múltiples backends (cross-platform)."""
    # Probar backends en orden de preferencia
    backends = []
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)  # Default/auto
    
    for backend in backends:
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            # Test read
            ret, _ = cap.read()
            if ret:
                print(f"[OK] Cámara abierta con backend {backend}")
                return cap
            cap.release()
    
    print("[ERROR] No se pudo abrir la cámara con ningún backend")
    return None


def main():
    output_csv = get_output_path()

    print(f"Salida: {output_csv.resolve()}")
    print("Cargando YOLO Pose...")
    get_pose_model()
    print("Modelo listo.")

    cap = open_camera()
    if cap is None:
        print("ERROR: No se pudo abrir la webcam. Verifica que no esté en uso por otra app.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    window_name = "Captura Dataset v2"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    # Forzar foco en la ventana
    cv2.waitKey(100)

    samples = []
    class_counts = {k: 0 for k in CLASES.keys()}
    recording_class = None
    paused = False
    countdown_active = False
    countdown_start = 0
    countdown_target_class = None

    print("\n=== CONTROLES ===")
    for k, v in CLASES.items():
        print(f"  [{k}] {v}  (toggle: presiona una vez para iniciar, otra para parar)")
    print("  [ESPACIO] Pausar/Reanudar / Parar grabación")
    print("  [Q/ESC]   Salir y guardar")
    print(f"\nMeta: {TARGET_PER_CLASS} muestras por clase ({TARGET_PER_CLASS * 6} total)")
    print(f"Countdown: {COUNTDOWN_SECONDS}s antes de empezar a grabar\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            feats = extract_and_normalize(frame, conf_threshold=CONF_THRESHOLD)
            display_frame = frame.copy()
            if feats is not None:
                kpts_xy = feats.reshape(11, 2)
                display_frame = draw_skeleton(display_frame, kpts_xy)

            # UI contadores
            y0 = 30
            for k, name in CLASES.items():
                count = class_counts[k]
                color = COLORS[k]
                status = " ✓" if count >= TARGET_PER_CLASS else ""
                text = f"[{k}] {name}: {count}/{TARGET_PER_CLASS}{status}"
                cv2.putText(display_frame, text, (10, y0),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                y0 += 22

            # Countdown
            if countdown_active:
                elapsed = time.time() - countdown_start
                remaining = COUNTDOWN_SECONDS - elapsed
                if remaining > 0:
                    count_text = f"{int(np.ceil(remaining))}"
                    text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 5, 10)[0]
                    cx = display_frame.shape[1] // 2 - text_size[0] // 2
                    cy = display_frame.shape[0] // 2 + text_size[1] // 2
                    overlay = display_frame.copy()
                    cv2.rectangle(overlay, (cx - 30, cy - text_size[1] - 20),
                                  (cx + text_size[0] + 30, cy + 20), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
                    cv2.putText(display_frame, count_text, (cx, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 255), 10)
                    prep_text = f"Preparate: {CLASES[countdown_target_class]}"
                    prep_size = cv2.getTextSize(prep_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                    px = display_frame.shape[1] // 2 - prep_size[0] // 2
                    cv2.putText(display_frame, prep_text, (px, cy - 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                else:
                    countdown_active = False
                    recording_class = countdown_target_class
                    countdown_target_class = None
                    print(f"  >> GRABANDO clase {recording_class}: {CLASES[recording_class]}")

            # Grabando
            if recording_class is not None:
                name = CLASES[recording_class]
                color = COLORS[recording_class]
                cv2.putText(display_frame, f"GRABANDO: {name}", (10, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                prog = class_counts[recording_class] / TARGET_PER_CLASS
                bar_w = int(300 * prog)
                cv2.rectangle(display_frame, (10, 190), (10 + 300, 210), (100, 100, 100), -1)
                cv2.rectangle(display_frame, (10, 190), (10 + bar_w, 210), color, -1)

            if paused:
                cv2.putText(display_frame, "PAUSADO - ESPACIO para continuar", (10, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(window_name, display_frame)

            # Guardar muestra
            if recording_class is not None and feats is not None and not countdown_active:
                sample = {f"feat_{i}": feats[i] for i in range(22)}
                sample["label"] = recording_class
                samples.append(sample)
                class_counts[recording_class] += 1
                if class_counts[recording_class] >= TARGET_PER_CLASS:
                    print(f"  -> Clase {recording_class} ({CLASES[recording_class]}) completa")
                    recording_class = None

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            elif key == ord(' '):
                if countdown_active:
                    countdown_active = False
                    countdown_target_class = None
                    print("  Countdown cancelado")
                elif recording_class is not None:
                    print(f"  >> Parado: {CLASES[recording_class]}")
                    recording_class = None
                else:
                    paused = not paused
                    print(f"{'Pausado' if paused else 'Reanudado'}")

            elif key in [ord(str(k)) for k in CLASES.keys()]:
                cls = int(chr(key))
                if class_counts[cls] >= TARGET_PER_CLASS:
                    print(f"  Clase {cls} ya completa ({TARGET_PER_CLASS}). Elige otra.")
                    continue

                if countdown_active:
                    if cls != countdown_target_class:
                        countdown_active = False
                        countdown_target_class = None
                    else:
                        countdown_active = False
                        countdown_target_class = None
                        print("  Countdown cancelado")
                        continue

                if recording_class == cls:
                    print(f"  >> Parado: {CLASES[cls]}")
                    recording_class = None
                else:
                    countdown_active = True
                    countdown_start = time.time()
                    countdown_target_class = cls
                    if recording_class is not None:
                        print(f"  >> Cambiando de {CLASES[recording_class]} a {CLASES[cls]}")
                        recording_class = None
                    print(f"  >> Countdown {COUNTDOWN_SECONDS}s para: {CLASES[cls]}")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if samples:
        df = pd.DataFrame(samples)
        feat_cols = [f"feat_{i}" for i in range(22)]
        df = df[feat_cols + ["label"]]
        df.to_csv(output_csv, index=False)
        print("\n" + "=" * 62)
        print("CAPTURA GUARDADA")
        print(f"  Archivo: {output_csv.resolve()}")
        print("  ENVIA este CSV a Daniel para reentrenar el modelo.")
        print("  El entrenamiento combina automaticamente todos los CSV de dataset/.")
        print("=" * 62)
        print(f"  Total muestras: {len(df)}")
        for k, v in CLASES.items():
            cnt = class_counts[k]
            print(f"  [{k}] {v}: {cnt}")
    else:
        print("\nNo se grabaron muestras. No se genero ningun CSV.")
        sys.exit(1)


if __name__ == "__main__":
    main()