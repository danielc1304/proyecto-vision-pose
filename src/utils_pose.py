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
import numpy as np
from ultralytics import YOLO


# Índices COCO de los 11 keypoints del tren superior que usamos:
# 0: Nariz, 3: Oreja izq, 4: Oreja der, 5: Hombro izq, 6: Hombro der,
# 7: Codo izq, 8: Codo der, 9: Muñeca izq, 10: Muñeca der,
# 11: Cadera izq, 12: Cadera der
UPPER_BODY_IDXS = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N_KEYPOINTS = len(UPPER_BODY_IDXS)  # 11
N_FEATURES = N_KEYPOINTS * 2        # 22 (x, y por keypoint)

# Modelo YOLO Pose global (se carga una sola vez)
_pose_model: Optional[YOLO] = None
_model_name = "yolo11n-pose.pt"


def get_pose_model() -> YOLO:
    """Carga y retorna el modelo YOLO Pose (singleton)."""
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO(_model_name)
    return _pose_model


def extract_keypoints(frame: np.ndarray, conf_threshold: float = 0.5) -> Optional[np.ndarray]:
    """
    Extrae keypoints del primer cuerpo detectado en el frame.

    Args:
        frame: Imagen BGR (H, W, 3) de OpenCV
        conf_threshold: Umbral mínimo de confianza para considerar detección válida

    Returns:
        Array (22,) con keypoints normalizados, o None si no hay detección válida
    """
    model = get_pose_model()
    results = model(frame, verbose=False, conf=conf_threshold)

    if not results or len(results) == 0:
        return None

    result = results[0]
    if result.keypoints is None or result.keypoints.data is None:
        return None

    kpts = result.keypoints.data.cpu().numpy()  # (N, 17, 3) -> [x, y, conf]

    if kpts.shape[0] == 0:
        return None

    # Tomar la primera persona detectada
    person_kpts = kpts[0]  # (17, 3)

    # Verificar confianza de hombros (clave para normalización)
    left_shoulder_conf = person_kpts[5, 2]
    right_shoulder_conf = person_kpts[6, 2]
    if left_shoulder_conf < conf_threshold or right_shoulder_conf < conf_threshold:
        return None

    # Seleccionar solo keypoints del tren superior
    upper_kpts = person_kpts[UPPER_BODY_IDXS]  # (11, 3)
    xy = upper_kpts[:, :2]  # (11, 2) solo x, y
    confs = upper_kpts[:, 2]  # (11,)

    # Verificar que al menos hombros tengan buena confianza
    if confs[3] < conf_threshold or confs[4] < conf_threshold:  # índices 3,4 = hombros en subarray
        return None

    return normalize_keypoints(xy)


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
    import cv2

    # Conexiones del esqueleto (índices en nuestro subarray de 11)
    connections = [
        (0, 1), (0, 2),      # Nariz -> orejas
        (1, 3), (2, 4),      # Orejas -> hombros
        (3, 4),              # Hombro izq -> hombro der
        (3, 5), (4, 6),      # Hombros -> codos
        (5, 7), (6, 8),      # Codos -> muñecas
        (3, 9), (4, 10),     # Hombros -> caderas
        (9, 10),             # Cadera izq -> cadera der
    ]

    h, w = frame.shape[:2]

    # Re-escalar keypoints normalizados a coordenadas de imagen
    # Usamos distancia entre hombros en píxeles como referencia visual
    # (aproximación simple para visualización)
    scale = min(w, h) * 0.3
    center_x, center_y = w // 2, h // 2

    points_px = []
    for kp in keypoints_xy:
        px = int(center_x + kp[0] * scale)
        py = int(center_y + kp[1] * scale)
        points_px.append((px, py))

    # Dibujar conexiones
    for i, j in connections:
        if i < len(points_px) and j < len(points_px):
            cv2.line(frame, points_px[i], points_px[j], (0, 255, 0), 2)

    # Dibujar puntos
    for px, py in points_px:
        cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

    return frame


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