"""
Lógica de monitoreo de ergonomía, suavizado temporal y Pausa Activa Guiada.

Separa el estado y las reglas de negocio de la interfaz Streamlit para facilitar
las pruebas unitarias y evitar acoplamiento con el ciclo de renderizado.
"""

from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Optional, Tuple

import platform
import cv2
import numpy as np
import torch

from utils_pose import draw_skeleton_on_frame, extract_pose_details, get_cpu_config

# Detectar macOS para backend de cámara y codecs
IS_MACOS = platform.system() == "Darwin"


CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",
    3: "CUELLO_DER",
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}

CLASE_LABELS = {
    0: "Postura erguida",
    1: "Postura encorvada",
    2: "Estiramiento cuello izquierdo",
    3: "Estiramiento cuello derecho",
    4: "Estiramiento brazos arriba",
    5: "Apertura pectoral",
}

CLASE_HINTS = {
    2: "Inclina suavemente la cabeza hacia tu hombro izquierdo y mantén 5 segundos.",
    3: "Inclina suavemente la cabeza hacia tu hombro derecho y mantén 5 segundos.",
    4: "Extiende ambos brazos hacia arriba sobre la cabeza y mantén 5 segundos.",
    5: "Coloca las manos detrás de la nuca con los codos abiertos y mantén 5 segundos.",
}

COLORS_BGR = {
    0: (0, 204, 0),
    1: (0, 0, 255),
    2: (255, 255, 0),
    3: (255, 136, 0),
    4: (255, 0, 255),
    5: (0, 220, 220),
}

N_CLASES = len(CLASES)
PAUSA_SEQUENCE = [2, 3, 4, 5]
PAUSA_DURATION_SEC = 5.0
DEFAULT_CONF_THRESHOLD = 0.55
DEFAULT_SLOUCH_ALERT_SEC = 10.0

BLACK_FRAME_RGB = None  # Se inicializa en __init__ según config


class PoseSmoother:
    """Suaviza probabilidades frame a frame mediante promedio móvil."""

    def __init__(self, window: int = 4, max_missed: int = 2):
        self.buffer: deque[np.ndarray] = deque(maxlen=window)
        self.max_missed = max_missed
        self.missed_count = 0
        self.last_result: Tuple[Optional[int], float, Optional[np.ndarray]] = (None, 0.0, None)

    def reset(self) -> None:
        self.buffer.clear()
        self.missed_count = 0
        self.last_result = (None, 0.0, None)

    def update(
        self,
        proba: Optional[np.ndarray],
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> Tuple[Optional[int], float, Optional[np.ndarray]]:
        if proba is None:
            self.missed_count += 1
            if self.missed_count > self.max_missed:
                self.buffer.clear()
                self.last_result = (None, 0.0, None)
                return self.last_result
            return self.last_result

        self.missed_count = 0
        self.buffer.append(np.asarray(proba, dtype=np.float64))
        avg_proba = np.mean(self.buffer, axis=0)
        pred = int(np.argmax(avg_proba))
        conf = float(avg_proba[pred])

        if conf < conf_threshold:
            self.last_result = (None, conf, avg_proba)
        else:
            self.last_result = (pred, conf, avg_proba)
        return self.last_result


@dataclass
class ErgonomicsTracker:
    """Controla métricas de postura y la máquina de estados de la Pausa Activa."""

    time_erguida: float = 0.0
    time_encorvada: float = 0.0
    slouch_streak: float = 0.0
    pausa_activa: bool = False
    pausa_paused: bool = False
    pausa_step: int = 0
    pausa_hold_elapsed: float = 0.0
    pausa_completed: list[bool] = field(default_factory=lambda: [False] * len(PAUSA_SEQUENCE))
    pausa_finished: bool = False

    def reset_metrics(self) -> None:
        self.time_erguida = 0.0
        self.time_encorvada = 0.0
        self.slouch_streak = 0.0

    def start_pausa(self) -> None:
        self.pausa_activa = True
        self.pausa_paused = False
        self.pausa_step = 0
        self.pausa_hold_elapsed = 0.0
        self.pausa_completed = [False] * len(PAUSA_SEQUENCE)
        self.pausa_finished = False
        self.slouch_streak = 0.0

    def stop_pausa(self) -> None:
        self.pausa_activa = False
        self.pausa_paused = False
        self.pausa_hold_elapsed = 0.0

    def toggle_pause_pausa(self) -> None:
        if self.pausa_activa and not self.pausa_finished:
            self.pausa_paused = not self.pausa_paused

    def skip_step(self) -> None:
        if not self.pausa_activa or self.pausa_finished:
            return
        if self.pausa_step < len(PAUSA_SEQUENCE):
            self.pausa_completed[self.pausa_step] = True
            self.pausa_step += 1
            self.pausa_hold_elapsed = 0.0
            if self.pausa_step >= len(PAUSA_SEQUENCE):
                self.pausa_finished = True

    def step(self, dt: float, smooth_pred: Optional[int]) -> None:
        """Actualiza métricas o progreso de ejercicio según la pose sostenida."""
        dt = max(0.0, min(float(dt), 0.5))
        if dt <= 0.0:
            return

        if not self.pausa_activa:
            if smooth_pred == 0:
                self.time_erguida += dt
                self.slouch_streak = 0.0
            elif smooth_pred == 1:
                self.time_encorvada += dt
                self.slouch_streak += dt
            else:
                self.slouch_streak = 0.0
            return

        if self.pausa_paused or self.pausa_finished:
            return

        if self.pausa_step < len(PAUSA_SEQUENCE):
            target_class = PAUSA_SEQUENCE[self.pausa_step]
            if smooth_pred == target_class:
                self.pausa_hold_elapsed += dt
                if self.pausa_hold_elapsed >= PAUSA_DURATION_SEC:
                    self.pausa_completed[self.pausa_step] = True
                    self.pausa_step += 1
                    self.pausa_hold_elapsed = 0.0
                    if self.pausa_step >= len(PAUSA_SEQUENCE):
                        self.pausa_finished = True

    @property
    def healthy_ratio(self) -> float:
        total = self.time_erguida + self.time_encorvada
        if total <= 0.0:
            return 100.0
        return (self.time_erguida / total) * 100.0


def format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def encode_jpeg(frame_rgb: np.ndarray, quality: int = 80) -> bytes:
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return b""
    return buf.tobytes()


def warmup_yolo_model(yolo_model) -> None:
    """Ejecuta una inferencia dummy para compilar kernels CUDA antes de abrir la cámara."""
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    dummy = np.zeros((config.input_resolution[1], config.input_resolution[0], 3), dtype=np.uint8)
    yolo_model(dummy, verbose=False, conf=0.5)


def _draw_label_banner(frame: np.ndarray, text: str, color_bgr: Tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (10, 10), (24 + tw, 24 + th + baseline), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (24 + tw, 24 + th + baseline), color_bgr, 1)
    cv2.putText(frame, text, (17, 17 + th), font, scale, color_bgr, thickness, cv2.LINE_AA)


def _draw_pausa_overlay(
    frame: np.ndarray,
    tracker: ErgonomicsTracker,
    smooth_pred: Optional[int],
) -> None:
    """Dibuja barra de progreso en vivo de Pausa Activa directamente sobre el video."""
    if not tracker.pausa_activa:
        return

    h, w = frame.shape[:2]
    bar_y1 = h - 42
    bar_y2 = h - 14
    cv2.rectangle(frame, (10, bar_y1 - 24), (w - 10, h - 8), (20, 20, 20), -1)

    if tracker.pausa_finished:
        msg = "PAUSA ACTIVA COMPLETADA (4/4)"
        cv2.putText(frame, msg, (18, bar_y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 118), 2, cv2.LINE_AA)
        cv2.rectangle(frame, (18, bar_y1 + 2), (w - 18, bar_y2), (0, 200, 100), -1)
        return

    target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
    ratio = min(tracker.pausa_hold_elapsed / PAUSA_DURATION_SEC, 1.0)
    is_holding = (not tracker.pausa_paused) and (smooth_pred == target_cls)
    color = (0, 230, 118) if is_holding else (0, 195, 255)
    status = "SOSTIENES BIEN" if is_holding else ("PAUSADO" if tracker.pausa_paused else "ADOPTA LA POSE")
    msg = f"Ej {tracker.pausa_step + 1}/{len(PAUSA_SEQUENCE)}: {CLASES[target_cls]} ({tracker.pausa_hold_elapsed:.1f}/{PAUSA_DURATION_SEC:.0f}s) [{status}]"
    cv2.putText(frame, msg, (18, bar_y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (18, bar_y1 + 4), (w - 18, bar_y2), (65, 65, 65), -1)
    fill_w = int((w - 36) * ratio)
    if fill_w > 0:
        cv2.rectangle(frame, (18, bar_y1 + 4), (18 + fill_w, bar_y2), color, -1)


class VideoStreamManager:
    """Hilo de captura de webcam, inferencia continua y servidor MJPEG local."""

    def __init__(self, mlp_model, yolo_model):
        self.mlp_model = mlp_model
        self.yolo_model = yolo_model
        self.camera_index = 0
        
        # Cargar configuración CPU
        self.config = get_cpu_config()
        
        self.conf_threshold = self.config.conf_threshold

        self._cap = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._frame_seq = 0

        # Frame negro según resolución configurada
        global BLACK_FRAME_RGB
        BLACK_FRAME_RGB = np.zeros(
            (self.config.input_resolution[1], self.config.input_resolution[0], 3), 
            dtype=np.uint8
        )
        
        self._latest_frame = BLACK_FRAME_RGB
        self._latest_jpeg: bytes = encode_jpeg(BLACK_FRAME_RGB, quality=self.config.mjpeg_jpeg_quality)
        self._latest_pred: Optional[int] = None
        self._latest_conf: float = 0.0
        self._latest_proba: Optional[np.ndarray] = None
        self._fps: float = 0.0
        self._camera_error: Optional[str] = None
        
        # PoseSmoother con configuración
        self._smoother = PoseSmoother(
            window=self.config.smoother_window, 
            max_missed=self.config.smoother_max_missed
        )

        self._http_server: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._mjpeg_port: Optional[int] = None
        self.tracker = ErgonomicsTracker()

    @property
    def is_running(self) -> bool:
        return self._running

    def reset_metrics(self) -> None:
        with self._lock:
            self.tracker.reset_metrics()

    def start_pausa(self) -> None:
        with self._lock:
            self.tracker.start_pausa()

    def stop_pausa(self) -> None:
        with self._lock:
            self.tracker.stop_pausa()

    def toggle_pause_pausa(self) -> None:
        with self._lock:
            self.tracker.toggle_pause_pausa()

    def skip_step(self) -> None:
        with self._lock:
            self.tracker.skip_step()

    def get_tracker_snapshot(self) -> ErgonomicsTracker:
        with self._lock:
            return ErgonomicsTracker(
                time_erguida=self.tracker.time_erguida,
                time_encorvada=self.tracker.time_encorvada,
                slouch_streak=self.tracker.slouch_streak,
                pausa_activa=self.tracker.pausa_activa,
                pausa_paused=self.tracker.pausa_paused,
                pausa_step=self.tracker.pausa_step,
                pausa_hold_elapsed=self.tracker.pausa_hold_elapsed,
                pausa_completed=list(self.tracker.pausa_completed),
                pausa_finished=self.tracker.pausa_finished,
            )

    def ensure_mjpeg_server(self) -> str:
        """Inicia (una sola vez) un servidor HTTP local para stream MJPEG a 30 FPS."""
        if self._http_server is None:
            manager = self

            class _MJPEGHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_GET(self):
                    if self.path.split("?")[0] != "/stream.mjpg":
                        self.send_response(404)
                        self.end_headers()
                        return

                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()

                    last_seq = -1
                    try:
                        while True:
                            with manager._frame_cond:
                                manager._frame_cond.wait_for(
                                    lambda: (manager._frame_seq != last_seq) or (not manager._running),
                                    timeout=0.5,
                                )
                                if not manager._running:
                                    break
                                jpeg = manager._latest_jpeg
                                last_seq = manager._frame_seq

                            if not jpeg:
                                continue

                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        return

            class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
                daemon_threads = True
                allow_reuse_address = True

            self._http_server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), _MJPEGHandler)
            self._mjpeg_port = int(self._http_server.server_address[1])
            self._http_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
            self._http_thread.start()

        return f"http://127.0.0.1:{self._mjpeg_port}/stream.mjpg"

    def set_conf_threshold(self, value: float) -> None:
        with self._lock:
            self.conf_threshold = float(value)

    def start(self, camera_index: int = 0) -> None:
        if self._running and self.camera_index == camera_index:
            return
        self.stop()
        self.camera_index = int(camera_index)
        self._camera_error = None
        self._smoother.reset()

        # En macOS: abrir/cerrar cámara en hilo principal PRIMERO para trigger diálogo de permisos
        # AVFoundation requiere esto; si se abre en worker thread, falla sin pedir permiso
        if IS_MACOS:
            _trigger_cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
            if _trigger_cap.isOpened():
                _trigger_cap.release()

        # Abrir, leer y liberar la cámara siempre dentro del mismo hilo worker
        # (evita bloqueos de COM STA / DirectShow en PyQt6 y Streamlit).
        self._init_event = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._init_event.wait(timeout=4.0)

    def stop(self) -> None:
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._cap = None

    def _capture_loop(self) -> None:
        cfg = self.config
        
        # Backend de cámara según SO: AVFoundation en macOS, DSHOW en Windows, default en Linux
        if IS_MACOS:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            with self._frame_cond:
                self._camera_error = (
                    f"No se pudo abrir la cámara (índice {self.camera_index}). "
                    "Verifica que no esté en uso por otra aplicación."
                )
                self._latest_frame = BLACK_FRAME_RGB
                self._latest_jpeg = encode_jpeg(BLACK_FRAME_RGB, quality=cfg.mjpeg_jpeg_quality)
                self._latest_pred = None
                self._latest_conf = 0.0
                self._latest_proba = None
                self._frame_seq += 1
                self._frame_cond.notify_all()
            self._running = False
            self._init_event.set()
            return

        # MJPG solo en Windows; en macOS/Linux dejar auto-negociación
        if cfg.force_mjpg_windows and not IS_MACOS:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, cfg.camera_buffer_size)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.input_resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.input_resolution[1])
        cap.set(cv2.CAP_PROP_FPS, cfg.camera_fps)
        self._cap = cap
        self._init_event.set()

        frame_counter = 0
        fps_t0 = time.perf_counter()
        fps_frames = 0
        last_step_t = time.perf_counter()

        last_raw_xy: Optional[np.ndarray] = None
        last_raw_confs: Optional[np.ndarray] = None
        last_smooth_pred: Optional[int] = None
        last_smooth_conf: float = 0.0
        last_avg_proba: Optional[np.ndarray] = None

        try:
            while self._running and self._cap is not None:
                ret, frame = self._cap.read()
                if not ret:
                    time.sleep(0.005)
                    continue

                frame_counter += 1
                fps_frames += 1

                with self._lock:
                    conf_threshold = self.conf_threshold

                # Ejecutar inferencia cada N frames (configurable) y conservar el último estado válido
                if frame_counter % cfg.frame_skip == 0:
                    details = extract_pose_details(frame, conf_threshold=0.5, model=self.yolo_model)
                    if details is not None:
                        feats, raw_xy, raw_confs = details
                        raw_proba = self.mlp_model.predict_proba([feats])[0]
                        smooth_pred, smooth_conf, avg_proba = self._smoother.update(
                            raw_proba, conf_threshold=conf_threshold
                        )
                        last_raw_xy = raw_xy
                        last_raw_confs = raw_confs
                        last_smooth_pred = smooth_pred
                        last_smooth_conf = smooth_conf
                        last_avg_proba = avg_proba
                    else:
                        smooth_pred, smooth_conf, avg_proba = self._smoother.update(
                            None, conf_threshold=conf_threshold
                        )
                        last_smooth_pred = smooth_pred
                        last_smooth_conf = smooth_conf
                        last_avg_proba = avg_proba
                        if smooth_pred is None:
                            last_raw_xy = None
                            last_raw_confs = None

                now_step = time.perf_counter()
                dt_step = now_step - last_step_t
                last_step_t = now_step

                with self._lock:
                    self.tracker.step(dt_step, last_smooth_pred)
                    tracker_snap = ErgonomicsTracker(
                        time_erguida=self.tracker.time_erguida,
                        time_encorvada=self.tracker.time_encorvada,
                        slouch_streak=self.tracker.slouch_streak,
                        pausa_activa=self.tracker.pausa_activa,
                        pausa_paused=self.tracker.pausa_paused,
                        pausa_step=self.tracker.pausa_step,
                        pausa_hold_elapsed=self.tracker.pausa_hold_elapsed,
                        pausa_completed=list(self.tracker.pausa_completed),
                        pausa_finished=self.tracker.pausa_finished,
                    )

                if last_raw_xy is not None and cfg.draw_skeleton:
                    frame = draw_skeleton_on_frame(frame, last_raw_xy, confs=last_raw_confs, conf_threshold=0.3)

                if last_smooth_pred is not None:
                    label = CLASES[last_smooth_pred]
                    color = COLORS_BGR.get(last_smooth_pred, (255, 255, 255))
                    _draw_label_banner(frame, f"{label} ({last_smooth_conf:.0%})", color)
                else:
                    _draw_label_banner(frame, "SIN POSE ESTABLE", (180, 180, 180))

                _draw_pausa_overlay(frame, tracker_snap, last_smooth_pred)

                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                jpeg_bytes = buf.tobytes() if ok else b""
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    current_fps = fps_frames / (now - fps_t0)
                    fps_t0 = now
                    fps_frames = 0
                else:
                    current_fps = None

                with self._frame_cond:
                    self._latest_frame = frame_rgb
                    self._latest_jpeg = jpeg_bytes
                    self._latest_pred = last_smooth_pred
                    self._latest_conf = last_smooth_conf
                    self._latest_proba = last_avg_proba
                    self._frame_seq += 1
                    if current_fps is not None:
                        self._fps = current_fps
                    self._frame_cond.notify_all()

                time.sleep(0.002)
        finally:
            if cap.isOpened():
                cap.release()
            self._cap = None

    def get_latest(self) -> Tuple[np.ndarray, Optional[int], float, Optional[np.ndarray], float, Optional[str]]:
        with self._lock:
            proba_copy = self._latest_proba.copy() if self._latest_proba is not None else None
            return (
                self._latest_frame,
                self._latest_pred,
                self._latest_conf,
                proba_copy,
                self._fps,
                self._camera_error,
            )


def get_compute_device_label() -> str:
    from cpu_config import get_cpu_config
    config = get_cpu_config()
    
    import platform
    is_macos = platform.system() == "Darwin"
    is_apple_silicon = is_macos and platform.machine() == "arm64"
    
    if is_apple_silicon and torch.backends.mps.is_available():
        return "GPU MPS (Apple Silicon)"
    if torch.cuda.is_available():
        return f"GPU CUDA ({torch.cuda.get_device_name(0)})"
    if config.use_onnxruntime:
        return "CPU (ONNX Runtime)"
    return "CPU (PyTorch)"
