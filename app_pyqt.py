"""
Monitor de Ergonomía + Pausas Activas - PyQt6 (Versión Estable Sin Flickering)

Fixes:
- Un solo camino de actualización: frame_ready signal → actualiza TODO
- Sin timer UI separado que compita
- pred_buffer y contadores solo en hilo de video
- UI 100% reactiva via signals/slots
- Cuello dividido en IZQ/DER (clases 2 y 3)
"""

import sys
import time
import cv2
import numpy as np
import joblib
from collections import deque
from pathlib import Path

from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, pyqtSlot, QTimer, QSize
)
from PyQt6.QtGui import (
    QImage, QPixmap, QFont, QColor, QPalette
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QProgressBar, QFrame, QGridLayout,
    QSizePolicy, QMessageBox
)

# Añadir src al path
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))
from utils_pose import extract_and_normalize, draw_skeleton, get_pose_model

# ============================================================
# CONSTANTES - Cuello dividido en IZQ/DER
# ============================================================
CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "CUELLO_IZQ",      # Cuello hacia izquierda
    3: "CUELLO_DER",      # Cuello hacia derecha
    4: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    5: "APERTURA_PECTORAL",
}

CLASE_NAMES = [CLASES[i] for i in range(6)]
N_CLASES = len(CLASE_NAMES)

COLORS_HEX = {
    0: "#00CC00", 1: "#FF0000", 2: "#00FFFF", 3: "#0088FF", 
    4: "#FF00FF", 5: "#FFFF00",
}
COLORS_BGR = {
    0: (0, 204, 0), 1: (0, 0, 255), 2: (255, 255, 0), 3: (255, 136, 0), 
    4: (255, 0, 255), 5: (0, 255, 255),
}

PAUSA_SEQUENCE = [2, 3, 4, 5]  # Cuello izq, Cuello der, Brazos, Pectoral
PAUSA_DURATION = 5

MODEL_PATH = Path(__file__).parent / "modelos" / "clasificador_mlp_v2.joblib"

SMOOTH_WINDOW = 7
CONF_THRESHOLD = 0.75

VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480


# ============================================================
# HILO DE VIDEO - TODO EL ESTADO VIVE AQUÍ
# ============================================================
class VideoCaptureThread(QThread):
    """Hilo único: captura 30 FPS, inferencia ~10 FPS, emite estado completo."""
    frame_ready = pyqtSignal(np.ndarray, int, float, object, float, float, int, float)  
    # frame_rgb, smooth_pred, smooth_conf, proba, time_erguida, time_encorvada, pausa_step, pausa_progress
    error_occurred = pyqtSignal(str)

    def __init__(self, mlp_model, yolo_model):
        super().__init__()
        self.mlp_model = mlp_model
        self.yolo_model = yolo_model
        self.running = False
        self.cap = None
        
        # Estado interno del hilo (single source of truth)
        self.pred_buffer = deque(maxlen=SMOOTH_WINDOW)
        self._frame_counter = 0
        self.time_erguida = 0.0
        self.time_encorvada = 0.0
        self.last_frame_time = time.time()
        
        # Pausa activa
        self.pausa_activa = False
        self.pausa_step = 0
        self.pausa_start = 0.0
        self.pausa_completed = [False] * 4
        
        # Estabilización de predicción (misma lógica que UI)
        self._stable_pred = -1
        self._pred_stable_count = 0
        self._pred_stable_threshold = 3

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.error_occurred.emit("No se pudo abrir la cámara")
            return

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        last_time = time.time()

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            self._frame_counter += 1
            do_inference = (self._frame_counter % 3 == 0)

            smooth_pred = None
            smooth_conf = 0.0
            proba = None

            if do_inference:
                feats = extract_and_normalize(frame, conf_threshold=0.5)
                if feats is not None:
                    pred, conf, proba = self.predict_pose(self.mlp_model, feats)
                    smooth_pred, smooth_conf = self.smooth_prediction(pred, conf)

                    # Dibujar esqueleto
                    kpts_xy = feats.reshape(11, 2)
                    frame = draw_skeleton(frame, kpts_xy)

                    # Overlay predicción
                    if smooth_pred is not None:
                        label = CLASES[smooth_pred]
                        color = COLORS_BGR[smooth_pred]
                        cv2.putText(frame, f"{label} ({smooth_conf:.0%})", (10, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Actualizar contadores de tiempo - usar tiempo real
            current_time = time.time()
            dt = current_time - self.last_frame_time
            self.last_frame_time = current_time

            # Estabilizar predicción (misma lógica que UI: 3 frames consecutivos)
            stable_pred = None
            if smooth_pred is not None:
                if smooth_pred == self._stable_pred:
                    self._pred_stable_count += 1
                else:
                    self._stable_pred = smooth_pred
                    self._pred_stable_count = 1
                
                if self._pred_stable_count >= self._pred_stable_threshold:
                    stable_pred = self._stable_pred
            else:
                self._pred_stable_count = 0

            # Actualizar contadores de tiempo postura general
            if stable_pred is not None:
                if stable_pred == 0:
                    self.time_erguida += dt
                elif stable_pred == 1:
                    self.time_encorvada += dt

            # Lógica pausa activa - USAR TIEMPO REAL ABSOLUTO con predicción ESTABLE
            pausa_step = self.pausa_step
            pausa_progress = 0.0
            if self.pausa_activa and self.pausa_step < 4:
                target_pose = PAUSA_SEQUENCE[self.pausa_step]
                current_time = time.time()
                
                # Usar timestamp absoluto para el progreso de pausa
                if not hasattr(self, '_pausa_pose_start_time'):
                    self._pausa_pose_start_time = None
                
                if stable_pred == target_pose:
                    # Pose correcta: iniciar o continuar contador
                    if self._pausa_pose_start_time is None:
                        self._pausa_pose_start_time = current_time
                    # Progreso = tiempo real transcurrido sosteniendo la pose
                    pausa_accumulated = current_time - self._pausa_pose_start_time
                else:
                    # Pose incorrecta: resetear temporizador
                    self._pausa_pose_start_time = None
                    pausa_accumulated = 0.0
                
                pausa_progress = min(pausa_accumulated / PAUSA_DURATION, 1.0)
                
                if pausa_progress >= 1.0:
                    self.pausa_completed[self.pausa_step] = True
                    self.pausa_step += 1
                    self._pausa_pose_start_time = None  # Reset para siguiente ejercicio

            # Actualizar contadores de tiempo postura general
            if stable_pred is not None:
                if stable_pred == 0:
                    self.time_erguida += dt
                elif stable_pred == 1:
                    self.time_encorvada += dt

            # Emitir TODO el estado - usar predicción ESTABLE
            pred_emit = stable_pred if stable_pred is not None else -1
            self.frame_ready.emit(
                frame_rgb, 
                pred_emit,
                smooth_conf, 
                proba,
                self.time_erguida,
                self.time_encorvada,
                self.pausa_step,
                pausa_progress
            )

            # Control ~30 FPS
            elapsed = time.time() - last_time
            sleep_time = max(0.033 - elapsed, 0)
            time.sleep(sleep_time)
            last_time = time.time()

    def stop(self):
        self.running = False
        self.wait(1000)
        if self.cap and self.cap.isOpened():
            self.cap.release()

    def predict_pose(self, model, features):
        proba = model.predict_proba([features])[0]
        pred = int(np.argmax(proba))
        confidence = float(proba[pred])
        return pred, confidence, proba

    def smooth_prediction(self, new_pred, new_conf):
        if new_conf >= CONF_THRESHOLD:
            self.pred_buffer.append(new_pred)
        if len(self.pred_buffer) == 0:
            return None, 0.0
        values, counts = np.unique(list(self.pred_buffer), return_counts=True)
        smooth_pred = int(values[np.argmax(counts)])
        smooth_conf = counts.max() / len(self.pred_buffer)
        return smooth_pred, smooth_conf

    def set_pausa_activa(self, activa: bool):
        self.pausa_activa = activa
        if activa:
            self.pausa_step = 0
            self.pausa_start = time.time()
            self.pausa_completed = [False] * 4


# ============================================================
# VENTANA PRINCIPAL - SOLO UI, SIN LÓGICA
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🪑 Monitor de Ergonomía + Pausas Activas")
        self.resize(1200, 700)
        self.setMinimumSize(1000, 600)

        self.mlp_model = None
        self.yolo_model = None
        self.video_thread = None

        # Estado para estabilidad UI (anti-flickering)
        self._stable_pred = -1
        self._pred_stable_count = 0
        self._pred_stable_threshold = 3  # Frames consecutivos para confirmar
        
        # Estado para pausa activa UI
        self._last_pred = -1

        self.init_ui()
        self.apply_styles()
        self.load_models_async()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # ===== IZQUIERDA: VIDEO =====
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(10)

        video_title = QLabel("📹 Video en tiempo real")
        video_title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        video_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(video_title)

        self.video_label = QLabel()
        self.video_label.setFixedSize(VIDEO_WIDTH, VIDEO_HEIGHT)
        self.video_label.setStyleSheet("""
            QLabel {
                border: 2px solid #333;
                border-radius: 8px;
                background-color: #1a1a1a;
            }
        """)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.video_label, alignment=Qt.AlignmentFlag.AlignCenter)
        left_layout.addStretch()

        # ===== DERECHA: DASHBOARD =====
        right_widget = QWidget()
        right_widget.setFixedWidth(400)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(15)

        dash_title = QLabel("📊 Dashboard de Ergonomía")
        dash_title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        dash_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(dash_title)

        # Métricas
        metrics_frame = QFrame()
        metrics_frame.setFrameShape(QFrame.Shape.StyledPanel)
        metrics_frame.setStyleSheet("QFrame { background: #2a2a2a; border-radius: 8px; }")
        metrics_layout = QGridLayout(metrics_frame)

        self.metric_erguida = self.create_metric("✅ Postura Erguida", "00:00", "#00CC00")
        self.metric_encorvada = self.create_metric("⚠️ Mala Postura", "00:00", "#FF0000")
        metrics_layout.addWidget(self.metric_erguida, 0, 0)
        metrics_layout.addWidget(self.metric_encorvada, 0, 1)
        right_layout.addWidget(metrics_frame)

        # Alerta
        self.alert_label = QLabel()
        self.alert_label.setWordWrap(True)
        self.alert_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.alert_label.setStyleSheet("""
            QLabel { padding: 12px; border-radius: 8px; font-weight: bold; font-size: 13px; }
        """)
        self.alert_label.hide()
        right_layout.addWidget(self.alert_label)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.HLine)
        sep1.setStyleSheet("color: #444;")
        right_layout.addWidget(sep1)

        # Pose actual
        pose_title = QLabel("🎯 Pose Actual")
        pose_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        right_layout.addWidget(pose_title)

        self.pose_label = QLabel("—")
        self.pose_label.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        self.pose_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pose_label.setStyleSheet("color: #888; padding: 10px;")
        right_layout.addWidget(self.pose_label)

        self.conf_label = QLabel("—")
        self.conf_label.setFont(QFont("Segoe UI", 11))
        self.conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_label.setStyleSheet("color: #aaa;")
        right_layout.addWidget(self.conf_label)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #444;")
        right_layout.addWidget(sep2)

        # Barras de probabilidad
        conf_title = QLabel("📈 Confianza por Clase")
        conf_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        right_layout.addWidget(conf_title)

        self.prob_bars = []
        for i, name in enumerate(CLASE_NAMES):
            row = QHBoxLayout()
            lbl = QLabel(name)
            lbl.setFixedWidth(130)
            lbl.setFont(QFont("Segoe UI", 9))
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(100 // N_CLASES)
            bar.setTextVisible(False)
            bar.setFixedHeight(18)
            bar.setStyleSheet(f"""
                QProgressBar {{
                    border: 1px solid #444; border-radius: 4px; background: #333;
                }}
                QProgressBar::chunk {{
                    background: {COLORS_HEX[i]}; border-radius: 3px;
                }}
            """)
            self.prob_bars.append(bar)
            row.addWidget(lbl)
            row.addWidget(bar)
            right_layout.addLayout(row)

        right_layout.addStretch()

        sep3 = QFrame()
        sep3.setFrameShape(QFrame.Shape.HLine)
        sep3.setStyleSheet("color: #444;")
        right_layout.addWidget(sep3)

        # Pausa Activa
        pausa_title = QLabel("🧘 Pausa Activa Guiada")
        pausa_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        right_layout.addWidget(pausa_title)

        self.pausa_btn = QPushButton("▶ Iniciar Pausa Activa")
        self.pausa_btn.setFixedHeight(45)
        self.pausa_btn.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.pausa_btn.setStyleSheet("""
            QPushButton { background: #00CC00; color: white; border: none; border-radius: 8px; font-weight: bold; }
            QPushButton:hover { background: #00AA00; }
        """)
        self.pausa_btn.clicked.connect(self.toggle_pausa)
        right_layout.addWidget(self.pausa_btn)

        self.pausa_info = QLabel()
        self.pausa_info.setWordWrap(True)
        self.pausa_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pausa_info.setStyleSheet("font-size: 12px; color: #ccc;")
        right_layout.addWidget(self.pausa_info)

        self.pausa_progress = QProgressBar()
        self.pausa_progress.setRange(0, 100)
        self.pausa_progress.setValue(0)
        self.pausa_progress.setTextVisible(True)
        self.pausa_progress.setStyleSheet("""
            QProgressBar {
                border: 1px solid #444; border-radius: 6px; background: #333;
                text-align: center; color: white; font-weight: bold;
            }
            QProgressBar::chunk { background: #00CC00; border-radius: 5px; }
        """)
        self.pausa_progress.hide()
        right_layout.addWidget(self.pausa_progress)

        self.pausa_status = QLabel()
        self.pausa_status.setWordWrap(True)
        self.pausa_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pausa_status.setStyleSheet("font-size: 12px; color: #aaa;")
        right_layout.addWidget(self.pausa_status)

        # Checklist
        self.checklist_labels = []
        for cls_idx in PAUSA_SEQUENCE:
            lbl = QLabel(f"⬜ {CLASES[cls_idx]}")
            lbl.setFont(QFont("Segoe UI", 10))
            lbl.setStyleSheet("color: #888; padding: 2px;")
            self.checklist_labels.append(lbl)
            right_layout.addWidget(lbl)

        main_layout.addWidget(left_widget, 1)
        main_layout.addWidget(right_widget)

    def create_metric(self, title, value, color):
        frame = QFrame()
        frame.setStyleSheet(f"QFrame {{ background: #2a2a2a; border-radius: 8px; border-left: 4px solid {color}; }}")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)

        title_lbl = QLabel(title)
        title_lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        title_lbl.setStyleSheet(f"color: {color};")

        value_lbl = QLabel(value)
        value_lbl.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        value_lbl.setStyleSheet("color: white;")

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(title_lbl)
        layout.addWidget(value_lbl)
        frame.value_label = value_lbl
        return frame

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow { background: #1e1e1e; }
            QLabel { color: #eee; }
            QProgressBar { background: #333; border-radius: 4px; }
        """)

    def load_models_async(self):
        self.statusBar().showMessage("Cargando modelos...")
        QTimer.singleShot(100, self._load_models)

    def _load_models(self):
        try:
            self.mlp_model = joblib.load(MODEL_PATH)
            self.yolo_model = get_pose_model()
            self.yolo_model.model.half()

            self.video_thread = VideoCaptureThread(self.mlp_model, self.yolo_model)
            self.video_thread.frame_ready.connect(self.on_frame_ready)
            self.video_thread.error_occurred.connect(self.on_video_error)
            self.video_thread.start()

            self.statusBar().showMessage("Modelos cargados - Iniciando cámara...", 3000)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudieron cargar los modelos:\n{e}")

    @pyqtSlot(np.ndarray, int, float, object, float, float, int, float)
    def on_frame_ready(self, frame_rgb, stable_pred, smooth_conf, proba, time_erguida, time_encorvada, pausa_step, pausa_progress):
        """ÚNICO punto de actualización UI - sin timers separados."""
        # Video - COPIA PROFUNDA para evitar flickering
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(frame_rgb.copy().data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(
            VIDEO_WIDTH, VIDEO_HEIGHT,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)

        # Métricas
        self.metric_erguida.value_label.setText(self.format_time(time_erguida))
        self.metric_encorvada.value_label.setText(self.format_time(time_encorvada))

        # Alerta - USA stable_pred directamente
        if stable_pred == 1 and time_encorvada > 10:
            self.show_alert("⚠️ ALERTA: Postura encorvada sostenida — Endereza la espalda", "#FF0000")
        elif stable_pred == 1:
            self.show_alert("⚠ Postura encorvada detectada", "#FFAA00")
        else:
            self.hide_alert()

        # Pose actual - USA stable_pred DIRECTAMENTE (sin re-estabilizar)
        if stable_pred >= 0:
            self._last_pred = stable_pred  # Actualizar INMEDIATAMENTE para pausa activa
            self.pose_label.setText(CLASES[stable_pred])
            self.pose_label.setStyleSheet(f"color: {COLORS_HEX[stable_pred]}; padding: 10px;")
            self.conf_label.setText(f"Confianza suavizada: {smooth_conf:.0%}")
        else:
            # No hay detección - NO cambiar _last_pred (mantener último para pausa)
            pass

        # Barras probabilidad
        if proba is not None:
            for i, bar in enumerate(self.prob_bars):
                bar.setValue(int(proba[i] * 100))

        # Pausa activa UI - USA stable_pred DIRECTAMENTE
        self.update_pausa_ui(pausa_step, pausa_progress, stable_pred)

    def update_pausa_ui(self, pausa_step, pausa_progress, stable_pred):
        if pausa_step < 4:
            current_name = CLASES[PAUSA_SEQUENCE[pausa_step]]
            self.pausa_info.setText(f"Ejercicio {pausa_step + 1}/4: <b>{current_name}</b>")
            pct = int(pausa_progress * 100)
            self.pausa_progress.setValue(pct)
            self.pausa_progress.setFormat(f"{int(pausa_progress * PAUSA_DURATION)} / {PAUSA_DURATION}s")
            self.pausa_progress.show()

            # Estado pose actual vs objetivo - USA stable_pred directamente
            pred = stable_pred
            if pred == PAUSA_SEQUENCE[pausa_step]:
                self.pausa_status.setText("✅ ¡Correcto! Mantén la posición...")
                self.pausa_status.setStyleSheet("color: #00CC00; font-size: 12px;")
            else:
                pred_name = CLASES[pred] if pred >= 0 else "Sin detección"
                target = CLASES[PAUSA_SEQUENCE[pausa_step]]
                self.pausa_status.setText(f"❌ Detectado: {pred_name}. Corrige a {target}.")
                self.pausa_status.setStyleSheet("color: #FF4444; font-size: 12px;")
        else:
            self.pausa_progress.hide()
            self.pausa_info.setText("🎉 <b>¡Pausa Activa completada!</b> Buen trabajo.")
            self.pausa_info.setStyleSheet("color: #00CC00; font-size: 13px;")

    @pyqtSlot(str)
    def on_video_error(self, msg):
        QMessageBox.critical(self, "Error de cámara", msg)

    def toggle_pausa(self):
        if self.video_thread.pausa_activa:
            self.video_thread.pausa_activa = False
            self.pausa_btn.setText("▶ Iniciar Pausa Activa")
            self.pausa_btn.setStyleSheet("""
                QPushButton { background: #00CC00; color: white; border: none; border-radius: 8px; font-weight: bold; }
                QPushButton:hover { background: #00AA00; }
            """)
            self.pausa_progress.hide()
        else:
            self.video_thread.pausa_activa = True
            self.video_thread.pausa_step = 0
            self.video_thread.pausa_start = time.time()
            self.video_thread.pausa_completed = [False] * 4
            self.pausa_btn.setText("⏸ Pausar")
            self.pausa_btn.setStyleSheet("""
                QPushButton { background: #FF8800; color: white; border: none; border-radius: 8px; font-weight: bold; }
                QPushButton:hover { background: #DD6600; }
            """)
            self.pausa_progress.show()

    def show_alert(self, text, color):
        self.alert_label.setText(text)
        self.alert_label.setStyleSheet(f"""
            QLabel {{ background: {color}20; border: 1px solid {color}; color: {color}; padding: 12px; border-radius: 8px; font-weight: bold; font-size: 13px; }}
        """)
        self.alert_label.show()

    def hide_alert(self):
        self.alert_label.hide()

    def format_time(self, seconds):
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"

    def closeEvent(self, event):
        if self.video_thread:
            self.video_thread.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(30, 30, 30))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Base, QColor(42, 42, 42))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(50, 50, 50))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Text, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.Button, QColor(42, 42, 42))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(238, 238, 238))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(0, 204, 0))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()