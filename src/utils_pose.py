"""
Módulo de utilidades para extracción y normalización de keypoints de pose humana.

Usa YOLO11-Pose (Ultralytics) para detectar 17 keypoints COCO y extrae
los 11 del tren superior, aplicando normalización espacial:
1. Centrado en el punto medio entre hombros
2. Escalado por la distancia entre hombros (invarianza a distancia cámara)

Retorna vector plano de 22 features (11 keypoints × 2 coordenadas x,y).
"""

from pathlib import Path
from typing import Optional, Tuple
import platform
import numpy as np
import torch
from ultralytics import YOLO


# Detectar macOS Apple Silicon para MPS
IS_MACOS = platform.system() == "Darwin"
IS_APPLE_SILICON = IS_MACOS and platform.machine() == "arm64"


# Índices COCO de los 11 keypoints del tren superior que usamos:
# 0: Nariz, 3: Oreja izq, 4: Oreja der, 5: Hombro izq, 6: Hombro der,
# 7: Codo izq, 8: Codo der, 9: Muñeca izq, 10: Muñeca der,
# 11: Cadera izq, 12: Cadera der
UPPER_BODY_IDXS = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N_KEYPOINTS = len(UPPER_BODY_IDXS)  # 11
N_FEATURES = N_KEYPOINTS * 2        # 22 (x, y por keypoint)

# Conexiones del esqueleto en el subarray de 11 keypoints
UPPER_CONNECTIONS = [
    (0, 1), (0, 2),      # Nariz -> orejas
    (1, 3), (2, 4),      # Orejas -> hombros
    (3, 4),              # Hombro izq -> hombro der
    (3, 5), (4, 6),      # Hombros -> codos
    (5, 7), (6, 8),      # Codos -> muñecas
    (3, 9), (4, 10),     # Hombros -> caderas
    (9, 10),             # Cadera izq -> cadera der
]

# Modelo YOLO Pose global (se carga una sola vez)
_pose_model: Optional[YOLO] = None
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "yolo11n-pose.pt"
_model_name = str(_DEFAULT_MODEL_PATH) if _DEFAULT_MODEL_PATH.exists() else "yolo11n-pose.pt"


def get_pose_model() -> YOLO:
    """Carga y retorna el modelo YOLO Pose (singleton)."""
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO(_model_name)
        # Prioridad: MPS (Apple Silicon) > CUDA > CPU
        if IS_APPLE_SILICON and torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        _pose_model.to(device)
    return _pose_model


def extract_pose_details(
    frame: np.ndarray,
    conf_threshold: float = 0.5,
    model: Optional[YOLO] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extrae keypoints normalizados, coordenadas reales en píxeles y confianzas.

    Args:
        frame: Imagen BGR (H, W, 3) de OpenCV
        conf_threshold: Umbral mínimo de confianza para hombros y detección
        model: Instancia opcional de YOLO Pose (usa singleton si es None)

    Returns:
        Tupla (features_norm (22,), raw_xy (11, 2), raw_confs (11,)) o None si no hay detección válida
    """
    pose_model = model if model is not None else get_pose_model()
    results = pose_model(frame, verbose=False, conf=conf_threshold)

    if not results or len(results) == 0:
        return None

    result = results[0]
    if result.keypoints is None or result.keypoints.data is None:
        return None

    kpts = result.keypoints.data.cpu().numpy()  # (N, 17, 3) -> [x, y, conf]
    if kpts.shape[0] == 0:
        return None

    person_kpts = kpts[0]  # (17, 3)
    upper_kpts = person_kpts[UPPER_BODY_IDXS]  # (11, 3)
    xy = upper_kpts[:, :2]
    confs = upper_kpts[:, 2]

    # Verificar confianza de hombros (índices 3 y 4 en el subarray)
    if confs[3] < conf_threshold or confs[4] < conf_threshold:
        return None

    return normalize_keypoints(xy), xy, confs


def extract_keypoints(frame: np.ndarray, conf_threshold: float = 0.5) -> Optional[np.ndarray]:
    """
    Extrae keypoints del primer cuerpo detectado en el frame.

    Args:
        frame: Imagen BGR (H, W, 3) de OpenCV
        conf_threshold: Umbral mínimo de confianza para considerar detección válida

    Returns:
        Array (22,) con keypoints normalizados, o None si no hay detección válida
    """
    details = extract_pose_details(frame, conf_threshold=conf_threshold)
    if details is None:
        return None
    return details[0]


def normalize_keypoints(keypoints_xy: np.ndarray) -> np.ndarray:
    """
    Normaliza keypoints para invarianza a posición y distancia de la persona.

    Proceso:
    1. Centrado: restar punto medio entre hombros (índices 3 y 4 del subarray)
    2. Escalado: dividir por distancia euclidiana entre hombros

    Args:
        keypoints_xy: Array (11, 2) con coordenadas x, y de los 11 keypoints

    Returns:
        Vector plano (22,) normalizado
    """
    # Índices en el subarray de 11 keypoints:
    # 0: nariz, 1: oreja_izq, 2: oreja_der, 3: hombro_izq, 4: hombro_der,
    # 5: codo_izq, 6: codo_der, 7: muneca_izq, 8: muneca_der,
    # 9: cadera_izq, 10: cadera_der
    left_shoulder = keypoints_xy[3]
    right_shoulder = keypoints_xy[4]

    # 1. Centrado en punto medio de hombros
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    centered = keypoints_xy - shoulder_center

    # 2. Escalado por distancia entre hombros
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_dist < 1e-6:  # evitar división por cero
        shoulder_dist = 1.0

    normalized = centered / shoulder_dist

    # Aplanar a vector de 22 features
    return normalized.flatten()


def extract_and_normalize(frame: np.ndarray, conf_threshold: float = 0.5) -> Optional[np.ndarray]:
    """
    Pipeline completo: extrae keypoints del frame y los normaliza.

    Args:
        frame: Imagen BGR de OpenCV
        conf_threshold: Umbral de confianza para detección

    Returns:
        Vector (22,) normalizado o None si falla
    """
    raw = extract_keypoints(frame, conf_threshold)
    if raw is None:
        return None
    return raw  # extract_keypoints ya normaliza internamente


def _draw_skeleton_points(
    frame: np.ndarray,
    points_px: list[Tuple[int, int]],
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dibuja conexiones y puntos de keypoints sobre un frame BGR."""
    import cv2

    n_pts = len(points_px)
    for i, j in UPPER_CONNECTIONS:
        if i < n_pts and j < n_pts:
            if valid_mask is not None and not (valid_mask[i] and valid_mask[j]):
                continue
            cv2.line(frame, points_px[i], points_px[j], (0, 255, 0), 2, cv2.LINE_AA)

    for idx, (px, py) in enumerate(points_px):
        if valid_mask is not None and not valid_mask[idx]:
            continue
        cv2.circle(frame, (px, py), 5, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, (0, 90, 0), 1, cv2.LINE_AA)

    return frame


def draw_skeleton_on_frame(
    frame: np.ndarray,
    raw_xy: np.ndarray,
    confs: Optional[np.ndarray] = None,
    conf_threshold: float = 0.3,
) -> np.ndarray:
    """Dibuja el esqueleto directamente sobre las coordenadas reales del cuerpo en píxeles."""
    h, w = frame.shape[:2]
    points_px = [(int(np.clip(kp[0], 0, w - 1)), int(np.clip(kp[1], 0, h - 1))) for kp in raw_xy]
    valid_mask = None
    if confs is not None:
        valid_mask = (confs >= conf_threshold) & ((raw_xy[:, 0] > 0) | (raw_xy[:, 1] > 0))
    return _draw_skeleton_points(frame, points_px, valid_mask=valid_mask)


def draw_skeleton(frame: np.ndarray, keypoints_xy: np.ndarray,
                  conf_threshold: float = 0.5) -> np.ndarray:
    """
    Dibuja esqueleto en el frame para visualización durante captura.

    Args:
        frame: Imagen BGR donde dibujar
        keypoints_xy: Array (11, 2) con keypoints ya normalizados (se reescala para dibujar)
        conf_threshold: No usado aquí, keypoints ya vienen filtrados

    Returns:
        Frame con esqueleto dibujado
    """
    h, w = frame.shape[:2]
    scale = min(w, h) * 0.3
    center_x, center_y = w // 2, h // 2
    points_px = [
        (int(center_x + kp[0] * scale), int(center_y + kp[1] * scale))
        for kp in keypoints_xy
    ]
    return _draw_skeleton_points(frame, points_px)


if __name__ == "__main__":
    # Test rápido con webcam
    import cv2
    cap = cv2.VideoCapture(0)
    print("Presiona 'q' para salir")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        feats = extract_and_normalize(frame)
        if feats is not None:
            # Reconstruir (11,2) para dibujar
            kpts_xy = feats.reshape(11, 2)
            frame = draw_skeleton(frame, kpts_xy)
            cv2.putText(frame, "KEYPOINTS OK", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "SIN DETECCION", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Test utils_pose", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()