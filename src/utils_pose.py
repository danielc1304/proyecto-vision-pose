"""
Módulo de utilidades para extracción y normalización de keypoints de pose humana.

Usa YOLO11-Pose (Ultralytics) para detectar 17 keypoints COCO y extrae
los 11 del tren superior, aplicando normalización espacial:
1. Centrado en el punto medio entre hombros
2. Escalado por la distancia entre hombros (invarianza a distancia cámara)

Retorna vector plano de 22 features (11 keypoints × 2 coordenadas x,y).

Soporte multi-backend: PyTorch, ONNX Runtime, ONNX INT8.
Configuración vía cpu_config.CPUConfig (variables de entorno).
"""

from pathlib import Path
from typing import Optional, Tuple
import platform
import numpy as np
import torch
from ultralytics import YOLO

# Importar configuración CPU
from cpu_config import CPUConfig, get_cpu_config, setup_torch_threads

# Aplicar configuración de hilos al importar
setup_torch_threads(get_cpu_config())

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
_onnx_session = None
_onnx_input_name = None
_onnx_output_names = None
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "yolo11n-pose.pt"


def get_cpu_config_override() -> 'CPUConfig':
    """Obtiene configuración CPU (permite override en tests)."""
    from cpu_config import get_cpu_config
    return get_cpu_config()


def get_model_path() -> str:
    """Obtiene ruta del modelo según configuración."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    model_path = Path(__file__).resolve().parent.parent / config.model_name
    if model_path.exists():
        return str(model_path)
    return config.model_name  # Dejar que ultralytics lo descargue


def get_onnx_model_path() -> str:
    """Obtiene ruta del modelo ONNX."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    if config.onnx_model_path:
        return config.onnx_model_path
    # Auto-generar nombre basado en modelo y resolución
    base = Path(config.model_name).stem
    w, h = config.input_resolution
    return str(Path(__file__).resolve().parent.parent / f"{base}_{w}x{h}.onnx")


def get_int8_model_path() -> str:
    """Obtiene ruta del modelo INT8."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    if config.int8_model_path:
        return config.int8_model_path
    base = Path(config.model_name).stem
    w, h = config.input_resolution
    return str(Path(__file__).resolve().parent.parent / f"{base}_{w}x{h}_int8.onnx")


# Modelo ONNX Runtime global (singleton)
_onnx_session = None
_onnx_input_name = None
_onnx_output_names = None


def _get_onnx_session():
    """Crea o retorna sesión ONNX Runtime (singleton)."""
    global _onnx_session, _onnx_input_name, _onnx_output_names
    
    if _onnx_session is not None:
        return _onnx_session, _onnx_input_name, _onnx_output_names
    
    from cpu_config import get_cpu_config, create_onnx_session
    config = get_cpu_config()
    
    if config.use_int8:
        onnx_path = get_int8_model_path()
    else:
        onnx_path = get_onnx_model_path()
    
    if not Path(onnx_path).exists():
        raise FileNotFoundError(
            f"Modelo ONNX no encontrado: {onnx_path}. "
            f"Ejecute export_yolo_to_onnx() primero."
        )
    
    from cpu_config import create_onnx_session
    
    _onnx_session = create_onnx_session(onnx_path, config.onnx_providers, config)
    _onnx_input_name = _onnx_session.get_inputs()[0].name
    _onnx_output_names = [o.name for o in _onnx_session.get_outputs()]
    
    return _onnx_session, _onnx_input_name, _onnx_output_names


def get_pose_model() -> YOLO:
    """Carga y retorna el modelo YOLO Pose (singleton PyTorch)."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO(get_model_path())
        
        # Prioridad: MPS (Apple Silicon) > CUDA > CPU
        if IS_APPLE_SILICON and torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        
        _pose_model.to(device)
        
        # Torch compile (PyTorch 2.0+)
        if config.use_torch_compile and hasattr(torch, 'compile'):
            try:
                _pose_model.model = torch.compile(
                    _pose_model.model, 
                    mode=config.torch_compile_mode
                )
                print(f"[INFO] Torch compile activado: {config.torch_compile_mode}")
            except Exception as e:
                print(f"[WARN] Torch compile falló: {e}")
        
        # Warmup
        dummy = np.zeros((config.input_resolution[1], config.input_resolution[0], 3), dtype=np.uint8)
        _pose_model(dummy, verbose=False, conf=0.5)
    
    return _pose_model


def get_onnx_model():
    """Obtiene modelo ONNX Runtime (para inferencia CPU optimizada)."""
    session, input_name, output_names = _get_onnx_session()
    return session, input_name, output_names


def is_using_onnx() -> bool:
    """Verifica si se está usando ONNX Runtime."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    return config.use_onnxruntime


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
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    # Usar threshold de configuración si no se especifica
    if conf_threshold == 0.5:  # valor por defecto
        conf_threshold = config.conf_threshold
    
    if config.use_onnxruntime:
        return _extract_pose_onnx(frame, conf_threshold)
    else:
        return _extract_pose_pytorch(frame, conf_threshold, model)


def _extract_pose_pytorch(
    frame: np.ndarray,
    conf_threshold: float,
    model: Optional[YOLO] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extracción usando PyTorch (original)."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    # Redimensionar frame a resolución de inferencia si es necesario
    h, w = frame.shape[:2]
    target_w, target_h = config.input_resolution
    if (w, h) != (target_w, target_h):
        import cv2
        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    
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


def _extract_pose_onnx(
    frame: np.ndarray,
    conf_threshold: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extracción usando ONNX Runtime (optimizado para CPU)."""
    import cv2
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    session, input_name, output_names = _get_onnx_session()
    
    # Preprocesamiento: letterbox + normalize
    h, w = frame.shape[:2]
    target_w, target_h = config.input_resolution
    
    # Letterbox para mantener aspect ratio
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Padding
    padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    padded[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
    
    # Normalize: BGR -> RGB, HWC -> CHW, 0-255 -> 0-1
    input_tensor = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    input_tensor = np.expand_dims(input_tensor, axis=0)  # (1, 3, H, W)
    
    # Inferencia ONNX
    outputs = session.run(output_names, {input_name: input_tensor})
    
    # Post-procesamiento YOLO Pose ONNX
    pred = outputs[0]
    
    # Procesar salida (formato ultralytics pose ONNX)
    if pred.ndim == 3 and pred.shape[1] == 17:  # (1, 17, 3)
        kpts = pred[0]  # (17, 3)
    elif pred.ndim == 3 and pred.shape[2] == 56:  # (1, n, 56) - formato det + pose
        kpts = pred[0, 0, -51:].reshape(17, 3)
    else:
        kpts = pred.reshape(-1, 17, 3)[0]
    
    if kpts.shape[0] == 0:
        return None
    
    upper_kpts = kpts[UPPER_BODY_IDXS]  # (11, 3)
    xy = upper_kpts[:, :2]
    confs = upper_kpts[:, 2]
    
    # Escalar coordenadas de vuelta a frame original
    # Deshacer letterbox
    xy[:, 0] = (xy[:, 0] - pad_left) / scale
    xy[:, 1] = (xy[:, 1] - pad_top) / scale
    
    # Verificar confianza de hombros
    if confs[3] < conf_threshold or confs[4] < conf_threshold:
        return None
    
    # Normalizar
    features = normalize_keypoints(xy)
    
    # También retornar xy en coordenadas originales para dibujo
    xy_orig = xy.copy()
    
    return features, xy_orig, confs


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
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    n_pts = len(points_px)
    for i, j in UPPER_CONNECTIONS:
        if i < n_pts and j < n_pts:
            if valid_mask is not None and not (valid_mask[i] and valid_mask[j]):
                continue
            cv2.line(frame, points_px[i], points_px[j], (0, 255, 0), config.skeleton_thickness, cv2.LINE_AA)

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
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    if not config.draw_skeleton:
        return frame
    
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
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    if not config.draw_skeleton:
        return frame
    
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