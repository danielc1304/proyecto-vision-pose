"""
Monitor de Ergonomía + Pausas Activas - Aplicación Desktop Nativa (PyQt6).

Uso:
    venv\\python.exe app_pyqt.py
"""

from pathlib import Path
import sys

import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pose_monitor import (  # noqa: E402
    CLASE_HINTS,
    CLASE_LABELS,
    CLASES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_SLOUCH_ALERT_SEC,
    N_CLASES,
    PAUSA_DURATION_SEC,
    PAUSA_SEQUENCE,
    format_time,
)

MODEL_PATH = Path(__file__).resolve().parent / "modelos" / "clasificador_mlp_v2.joblib"

COLORS_HEX = {
    0: "#22c55e",
    1: "#ef4444",
    2: "#06b6d4",
    3: "#3b82f6",
    4: "#d946ef",
    5: "#eab308",
}


class ModelLoaderThread(QThread):
    """Carga MLP, YOLO11-Pose y calienta CUDA/MPS fuera del hilo de interfaz."""

    models_ready = pyqtSignal(object, object)
    load_failed = pyqtSignal(str)

    def run(self):
        try:
            import platform
            import joblib
            import torch
            from pose_monitor import warmup_yolo_model
            from utils_pose import get_pose_model

            mlp_model = joblib.load(MODEL_PATH)
            yolo_model = get_pose_model()
            
            # Detectar dispositivo: MPS (Apple Silicon) > CUDA > CPU
            is_macos = platform.system() == "Darwin"
            is_apple_silicon = is_macos and platform.machine() == "arm64"
            
            if is_apple_silicon and torch.backends.mps.is_available():
                # MPS: no usar .half() (FP16), MPS usa FP32 nativamente
                warmup_yolo_model(yolo_model)
            elif torch.cuda.is_available():
                # CUDA: sí usar FP16 para 2x velocidad
                yolo_model.model.half()
                warmup_yolo_model(yolo_model)
            else:
                # CPU: solo warmup
                warmup_yolo_model(yolo_model)
                
            self.models_ready.emit(mlp_model, yolo_model)
        except Exception as exc:
            self.load_failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Monitor de Ergonomía y Pausas Activas (PyQt6)")
        self.resize(1160, 740)
        self.setMinimumSize(1000, 640)

        self.stream_manager = None
        self.loader_thread: ModelLoaderThread | None = None
        self._last_error_shown: str | None = None

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)  # ~30 FPS
        self.ui_timer.timeout.connect(self._on_tick)

        self._init_ui()
        self._apply_styles()
        QTimer.singleShot(50, self._start_loading_models)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(18)
        main_layout.setContentsMargins(18, 18, 18, 18)

        # ===== IZQUIERDA: VIDEO EN TIEMPO REAL =====
        left_panel = QFrame()
        left_panel.setObjectName("card")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        video_title = QLabel("Video en tiempo real")
        video_title.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        left_layout.addWidget(video_title)

        self.video_label = QLabel("Cargando modelos y calentando GPU...\n(unos segundos la primera vez)")
        self.video_label.setFixedSize(640, 480)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet(
            "background-color: #111; border: 1px solid #333; border-radius: 8px; color: #aaa; font-size: 13px;"
        )
        left_layout.addWidget(self.video_label, alignment=Qt.AlignmentFlag.AlignCenter)

        self.pose_status_label = QLabel("Pose: Cargando modelos...")
        self.pose_status_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        left_layout.addWidget(self.pose_status_label)

        self.fps_label = QLabel("FPS de captura: 0.0")
        self.fps_label.setStyleSheet("color: #9ca3af;")
        left_layout.addWidget(self.fps_label)
        left_layout.addStretch()

        # ===== DERECHA: DASHBOARD + PAUSA ACTIVA =====
        right_panel = QWidget()
        right_panel.setFixedWidth(450)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(12)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.alert_banner = QLabel("Inicializando modelos...")
        self.alert_banner.setWordWrap(True)
        self.alert_banner.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.alert_banner.setStyleSheet(
            "background: #1f2937; color: #e5e7eb; padding: 10px; border-radius: 8px;"
        )
        right_layout.addWidget(self.alert_banner)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.lbl_erguida = self._make_kpi_card(kpi_row, "Postura erguida", "00:00", "#22c55e")
        self.lbl_encorvada = self._make_kpi_card(kpi_row, "Mala postura", "00:00", "#ef4444")
        self.lbl_salud = self._make_kpi_card(kpi_row, "Salud postural", "100%", "#38bdf8")
        right_layout.addLayout(kpi_row)

        btn_reset = QPushButton("Reiniciar métricas")
        btn_reset.clicked.connect(self._reset_metrics)
        right_layout.addWidget(btn_reset)

        probs_frame = QFrame()
        probs_frame.setObjectName("card")
        probs_layout = QVBoxLayout(probs_frame)
        probs_layout.setSpacing(6)

        probs_title = QLabel("Probabilidad por clase")
        probs_title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        probs_layout.addWidget(probs_title)

        self.prob_bars: list[QProgressBar] = []
        self.prob_pct_labels: list[QLabel] = []
        for i in range(N_CLASES):
            row = QHBoxLayout()
            name_lbl = QLabel(CLASE_LABELS[i])
            name_lbl.setFixedWidth(185)
            name_lbl.setStyleSheet(f"color: {COLORS_HEX[i]}; font-weight: 600;")

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(14)
            bar.setStyleSheet(
                "QProgressBar { background: #262626; border: 1px solid #3f3f46; border-radius: 4px; }"
                f"QProgressBar::chunk {{ background: {COLORS_HEX[i]}; border-radius: 3px; }}"
            )

            pct_lbl = QLabel("0%")
            pct_lbl.setFixedWidth(42)
            pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            row.addWidget(name_lbl)
            row.addWidget(bar, 1)
            row.addWidget(pct_lbl)
            probs_layout.addLayout(row)

            self.prob_bars.append(bar)
            self.prob_pct_labels.append(pct_lbl)

        right_layout.addWidget(probs_frame)

        pausa_frame = QFrame()
        pausa_frame.setObjectName("card")
        pausa_layout = QVBoxLayout(pausa_frame)
        pausa_layout.setSpacing(8)

        pausa_title = QLabel("Pausa activa guiada (5s sostenidos por ejercicio)")
        pausa_title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        pausa_layout.addWidget(pausa_title)

        self.pausa_info_label = QLabel("Presiona Iniciar para comenzar los 4 estiramientos.")
        self.pausa_info_label.setWordWrap(True)
        self.pausa_info_label.setStyleSheet("color: #d1d5db;")
        pausa_layout.addWidget(self.pausa_info_label)

        self.pausa_progress = QProgressBar()
        self.pausa_progress.setRange(0, 100)
        self.pausa_progress.setValue(0)
        self.pausa_progress.setFormat("0.0s / 5s")
        self.pausa_progress.setFixedHeight(22)
        pausa_layout.addWidget(self.pausa_progress)

        self.pausa_feedback_label = QLabel("")
        self.pausa_feedback_label.setWordWrap(True)
        pausa_layout.addWidget(self.pausa_feedback_label)

        self.step_labels: list[QLabel] = []
        steps_row = QHBoxLayout()
        for cls_id in PAUSA_SEQUENCE:
            lbl = QLabel(f"• {CLASES[cls_id][:10]}")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("background: #262626; padding: 4px; border-radius: 4px; color: #9ca3af;")
            steps_row.addWidget(lbl)
            self.step_labels.append(lbl)
        pausa_layout.addLayout(steps_row)

        controls_row = QHBoxLayout()
        self.btn_start = QPushButton("Iniciar pausa activa")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.clicked.connect(self._start_pausa)

        self.btn_pause = QPushButton("Pausar")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_pause.setVisible(False)

        self.btn_skip = QPushButton("Saltar")
        self.btn_skip.clicked.connect(self._skip_step)
        self.btn_skip.setVisible(False)

        self.btn_stop = QPushButton("Detener")
        self.btn_stop.clicked.connect(self._stop_pausa)
        self.btn_stop.setVisible(False)

        controls_row.addWidget(self.btn_start)
        controls_row.addWidget(self.btn_pause)
        controls_row.addWidget(self.btn_skip)
        controls_row.addWidget(self.btn_stop)
        pausa_layout.addLayout(controls_row)

        right_layout.addWidget(pausa_frame)
        right_layout.addStretch()

        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(right_panel)

    def _make_kpi_card(self, parent_layout: QHBoxLayout, title: str, initial: str, color: str) -> QLabel:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        v_lbl = QLabel(initial)
        v_lbl.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        v_lbl.setStyleSheet(f"color: {color};")
        lay.addWidget(t_lbl)
        lay.addWidget(v_lbl)
        parent_layout.addWidget(card)
        return v_lbl

    def _apply_styles(self):
        self.setStyleSheet(
            """
            QMainWindow { background: #141416; }
            QLabel { color: #f3f4f6; }
            QFrame#card { background: #1c1c21; border: 1px solid #2e2e36; border-radius: 10px; padding: 8px; }
            QPushButton {
                background: #2b2b34; color: #f3f4f6; border: 1px solid #3f3f46;
                border-radius: 6px; padding: 7px 12px; font-weight: 600;
            }
            QPushButton:hover { background: #383844; }
            QPushButton#primaryBtn { background: #2563eb; border-color: #3b82f6; }
            QPushButton#primaryBtn:hover { background: #1d4ed8; }
            """
        )

    def _start_loading_models(self):
        self.statusBar().showMessage("Cargando modelos YOLO11-Pose y MLP v2...")
        self.loader_thread = ModelLoaderThread(self)
        self.loader_thread.models_ready.connect(self._on_models_ready)
        self.loader_thread.load_failed.connect(self._on_models_failed)
        self.loader_thread.start()

    def _on_models_ready(self, mlp_model, yolo_model):
        from pose_monitor import VideoStreamManager

        self.stream_manager = VideoStreamManager(mlp_model, yolo_model)
        self.stream_manager.set_conf_threshold(DEFAULT_CONF_THRESHOLD)
        self.stream_manager.start(camera_index=0)
        self.ui_timer.start()
        self.statusBar().showMessage("Cámara activa - Sistema listo", 3000)

    def _on_models_failed(self, err_msg: str):
        self.statusBar().showMessage("Error al cargar modelos")
        QMessageBox.critical(self, "Error al iniciar", f"No se pudieron cargar los modelos:\n{err_msg}")

    def _reset_metrics(self):
        if self.stream_manager is not None:
            self.stream_manager.reset_metrics()

    def _start_pausa(self):
        if self.stream_manager is not None:
            self.stream_manager.start_pausa()

    def _toggle_pause(self):
        if self.stream_manager is not None:
            self.stream_manager.toggle_pause_pausa()

    def _skip_step(self):
        if self.stream_manager is not None:
            self.stream_manager.skip_step()

    def _stop_pausa(self):
        if self.stream_manager is not None:
            self.stream_manager.stop_pausa()

    def _sync_pausa_buttons(self, tracker):
        active = tracker.pausa_activa
        finished = tracker.pausa_finished
        self.btn_start.setVisible((not active) or finished)
        self.btn_start.setText("Repetir pausa activa" if finished else "Iniciar pausa activa")
        self.btn_pause.setVisible(active and not finished)
        self.btn_pause.setText("Reanudar" if tracker.pausa_paused else "Pausar")
        self.btn_skip.setVisible(active and not finished)
        self.btn_stop.setVisible(active)

    def _on_tick(self):
        if self.stream_manager is None:
            return

        frame_rgb, smooth_pred, smooth_conf, proba, fps, cam_err = self.stream_manager.get_latest()

        if cam_err and cam_err != self._last_error_shown:
            self._last_error_shown = cam_err
            self.video_label.setText(cam_err)
            self.alert_banner.setText(cam_err)
            self.alert_banner.setStyleSheet(
                "background: #7f1d1d; color: #fecaca; padding: 10px; border-radius: 8px;"
            )
            return

        contig = np.ascontiguousarray(frame_rgb)
        h, w, ch = contig.shape
        q_img = QImage(contig.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img).scaled(
            640, 480, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)
        self.fps_label.setText(f"FPS de captura: {fps:.1f}")

        if smooth_pred is not None:
            self.pose_status_label.setText(f"Pose: {CLASE_LABELS[smooth_pred]} ({smooth_conf:.0%})")
        else:
            self.pose_status_label.setText("Pose: Sin detección estable")

        for i in range(N_CLASES):
            val = int(round(float(proba[i]) * 100)) if proba is not None else 0
            self.prob_bars[i].setValue(val)
            self.prob_pct_labels[i].setText(f"{val}%")

        tracker = self.stream_manager.get_tracker_snapshot()
        self.lbl_erguida.setText(format_time(tracker.time_erguida))
        self.lbl_encorvada.setText(format_time(tracker.time_encorvada))
        self.lbl_salud.setText(f"{tracker.healthy_ratio:.0f}%")

        if tracker.pausa_activa:
            self.alert_banner.setText("Modo Pausa Activa Guiada en curso")
            self.alert_banner.setStyleSheet(
                "background: #1e3a8a; color: #dbeafe; padding: 10px; border-radius: 8px;"
            )
        elif smooth_pred == 1 and tracker.slouch_streak >= DEFAULT_SLOUCH_ALERT_SEC:
            self.alert_banner.setText(
                f"ALERTA: Postura encorvada sostenida ({tracker.slouch_streak:.0f}s). Endereza la espalda."
            )
            self.alert_banner.setStyleSheet(
                "background: #7f1d1d; color: #fecaca; padding: 10px; border-radius: 8px;"
            )
        elif smooth_pred == 1:
            self.alert_banner.setText(f"Atención: Postura encorvada ({tracker.slouch_streak:.1f}s)")
            self.alert_banner.setStyleSheet(
                "background: #78350f; color: #fde68a; padding: 10px; border-radius: 8px;"
            )
        elif smooth_pred == 0:
            self.alert_banner.setText("Postura erguida correcta")
            self.alert_banner.setStyleSheet(
                "background: #14532d; color: #bbf7d0; padding: 10px; border-radius: 8px;"
            )
        else:
            self.alert_banner.setText("Esperando detección estable frente a la cámara...")
            self.alert_banner.setStyleSheet(
                "background: #1f2937; color: #e5e7eb; padding: 10px; border-radius: 8px;"
            )

        self._sync_pausa_buttons(tracker)
        if not tracker.pausa_activa:
            self.pausa_info_label.setText("Presiona Iniciar para comenzar los 4 estiramientos (5s c/u).")
            self.pausa_progress.setValue(0)
            self.pausa_progress.setFormat("0.0s / 5s")
            self.pausa_feedback_label.setText("")
        elif tracker.pausa_finished:
            self.pausa_info_label.setText("¡Pausa activa completada! Excelente trabajo.")
            self.pausa_progress.setValue(100)
            self.pausa_progress.setFormat("5.0s / 5s (Completado)")
            self.pausa_feedback_label.setText("")
        else:
            target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
            target_name = CLASE_LABELS[target_cls]
            self.pausa_info_label.setText(
                f"Ejercicio {tracker.pausa_step + 1}/4: {target_name}\n{CLASE_HINTS[target_cls]}"
            )
            pct = int(min(tracker.pausa_hold_elapsed / PAUSA_DURATION_SEC, 1.0) * 100)
            self.pausa_progress.setValue(pct)
            self.pausa_progress.setFormat(f"{tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s")

            if tracker.pausa_paused:
                self.pausa_feedback_label.setText("En pausa.")
                self.pausa_feedback_label.setStyleSheet("color: #fbbf24;")
            elif smooth_pred == target_cls:
                self.pausa_feedback_label.setText(f"Correcto: sosteniendo {target_name}...")
                self.pausa_feedback_label.setStyleSheet("color: #4ade80; font-weight: 600;")
            elif smooth_pred is not None:
                self.pausa_feedback_label.setText(
                    f"Detectado: {CLASE_LABELS[smooth_pred]}. Corrige hacia {target_name}."
                )
                self.pausa_feedback_label.setStyleSheet("color: #f87171;")
            else:
                self.pausa_feedback_label.setText(f"Adopta la pose: {target_name}")
                self.pausa_feedback_label.setStyleSheet("color: #9ca3af;")

        for idx, lbl in enumerate(self.step_labels):
            if tracker.pausa_completed[idx]:
                lbl.setStyleSheet("background: #14532d; color: #bbf7d0; padding: 4px; border-radius: 4px;")
            elif tracker.pausa_activa and not tracker.pausa_finished and idx == tracker.pausa_step:
                lbl.setStyleSheet("background: #1e3a8a; color: #dbeafe; padding: 4px; border-radius: 4px;")
            else:
                lbl.setStyleSheet("background: #262626; color: #9ca3af; padding: 4px; border-radius: 4px;")

    def closeEvent(self, event):
        self.ui_timer.stop()
        if self.loader_thread is not None and self.loader_thread.isRunning():
            self.loader_thread.wait(2000)
        if self.stream_manager is not None:
            self.stream_manager.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(20, 20, 22))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(243, 244, 246))
    palette.setColor(QPalette.ColorRole.Base, QColor(28, 28, 33))
    palette.setColor(QPalette.ColorRole.Text, QColor(243, 244, 246))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
