"""
Aplicación Streamlit: Monitor de Ergonomía y Pausas Activas en tiempo real.

Uso:
    streamlit run src/app.py

Componentes:
- Columna izq: Video webcam con overlay de esqueleto y predicción (fragment para ~10 FPS UI)
- Columna der: Dashboard con métricas, alertas y modo Pausa Activa

Arquitectura: @st.fragment para video + hilo de fondo captura continua (~30 FPS)
"""

import sys
import time
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Añadir src al path
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))
from utils_pose import extract_and_normalize, draw_skeleton, get_pose_model

# Configuración de página
st.set_page_config(
    page_title="Monitor de Ergonomía + Pausas Activas",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Constantes
CLASES = {
    0: "POSTURA_ERGUIDA",
    1: "POSTURA_ENCORVADA",
    2: "ESTIRAMIENTO_CUELLO",
    3: "ESTIRAMIENTO_BRAZOS_ARRIBA",
    4: "APERTURA_PECTORAL",
}

CLASE_NAMES = [CLASES[i] for i in range(5)]
COLORS = {
    0: "#00CC00",  # Verde
    1: "#FF0000",  # Rojo
    2: "#FFFF00",  # Amarillo/Cian
    3: "#FF00FF",  # Magenta
    4: "#00FFFF",  # Cian
}

PAUSA_SEQUENCE = [2, 3, 4]  # Cuello, Brazos arriba, Apertura pectoral
PAUSA_DURATION = 5  # segundos por ejercicio

MODEL_PATH = Path(__file__).parent.parent / "modelos" / "clasificador_mlp.joblib"

# Suavizado temporal
SMOOTH_WINDOW = 7
CONF_THRESHOLD = 0.75


@st.cache_resource
def load_model():
    """Carga modelo MLP (cacheado)."""
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_yolo():
    """Carga modelo YOLO Pose (cacheado)."""
    return get_pose_model()


def predict_pose(model, features):
    """Predice clase y probabilidad."""
    proba = model.predict_proba([features])[0]
    pred = int(np.argmax(proba))
    confidence = float(proba[pred])
    return pred, confidence, proba


def smooth_prediction(buffer, new_pred, new_conf):
    """Suavizado temporal: moda de últimas N predicciones con conf > threshold."""
    if new_conf >= CONF_THRESHOLD:
        buffer.append(new_pred)
    if len(buffer) == 0:
        return None, 0.0
    values, counts = np.unique(list(buffer), return_counts=True)
    smooth_pred = int(values[np.argmax(counts)])
    smooth_conf = counts.max() / len(buffer)
    return smooth_pred, smooth_conf


def format_time(seconds):
    """Formatea segundos a MM:SS."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


class VideoCaptureThread:
    """Hilo de captura de video continuo (~30 FPS)."""

    def __init__(self):
        # Usar DirectShow en Windows para evitar errores MSMF
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = False
        self.thread = None
        self.latest_frame = None
        self.latest_feats = None
        self.latest_pred = None
        self.latest_conf = 0.0
        self.latest_proba = None
        self.lock = threading.Lock()
        self.mlp_model = None
        self.yolo_model = None

    def start(self, mlp_model, yolo_model):
        if self.running:
            return
        self.mlp_model = mlp_model
        self.yolo_model = yolo_model
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()

    def _capture_loop(self):
        pred_buffer = deque(maxlen=SMOOTH_WINDOW)
        last_time = time.time()
        consecutive_failures = 0
        max_failures = 10

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.cap.release()
                    time.sleep(0.5)
                    self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    consecutive_failures = 0
                time.sleep(0.01)
                continue

            consecutive_failures = 0

            # Inferencia
            feats = extract_and_normalize(frame, conf_threshold=0.5)

            smooth_pred = None
            smooth_conf = 0.0
            proba = None

            if feats is not None:
                pred, conf, proba = predict_pose(self.mlp_model, feats)
                smooth_pred, smooth_conf = smooth_prediction(pred_buffer, pred, conf)

                # Dibujar esqueleto
                kpts_xy = feats.reshape(11, 2)
                frame = draw_skeleton(frame, kpts_xy)

                # Overlay predicción
                if smooth_pred is not None:
                    label = CLASES[smooth_pred]
                    color_bgr = tuple(int(COLORS[smooth_pred].lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
                    cv2.putText(frame, f"{label} ({smooth_conf:.0%})", (10, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color_bgr, 2)

            # Convertir a RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Guardar con lock
            with self.lock:
                self.latest_frame = frame_rgb
                self.latest_feats = feats
                self.latest_pred = smooth_pred
                self.latest_conf = smooth_conf
                self.latest_proba = proba

            # Control de FPS ~30
            elapsed = time.time() - last_time
            sleep_time = max(0.033 - elapsed, 0)
            time.sleep(sleep_time)
            last_time = time.time()

    def get_latest(self):
        with self.lock:
            return (
                self.latest_frame,
                self.latest_feats,
                self.latest_pred,
                self.latest_conf,
                self.latest_proba
            )


def init_session_state():
    """Inicializa estado de sesión."""
    defaults = {
        "pred_buffer": deque(maxlen=SMOOTH_WINDOW),
        "time_erguida": 0.0,
        "time_encorvada": 0.0,
        "last_frame_time": time.time(),
        "pausa_activa": False,
        "pausa_step": 0,
        "pausa_start": 0.0,
        "pausa_completed": [False, False, False],
        "video_thread": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ============================================================
# FRAGMENT: Video en tiempo real (se actualiza independientemente)
# ============================================================
@st.fragment(run_every=0.1)  # 100ms = 10 FPS UI update
def video_fragment(video_thread, metric_erguida, metric_encorvada, alert_placeholder,
                   pose_placeholder, conf_placeholder, prob_bars):
    """Fragment que actualiza solo el video y métricas relacionadas."""
    frame_rgb, feats, smooth_pred, smooth_conf, proba = video_thread.get_latest()

    current_time = time.time()
    dt = current_time - st.session_state.last_frame_time
    st.session_state.last_frame_time = current_time

    # Actualizar contadores y buffer con predicción suavizada
    if smooth_pred is not None:
        st.session_state.pred_buffer.append(smooth_pred)
        if smooth_pred == 0:
            st.session_state.time_erguida += dt
        elif smooth_pred == 1:
            st.session_state.time_encorvada += dt

    # Actualizar placeholders del fragment
    if frame_rgb is not None:
        st.image(frame_rgb, channels="RGB", width='stretch')

    metric_erguida.metric("✅ Postura Erguida", format_time(st.session_state.time_erguida))
    metric_encorvada.metric("⚠️ Mala Postura", format_time(st.session_state.time_encorvada))

    if smooth_pred == 1 and st.session_state.time_encorvada > 10:
        alert_placeholder.error("⚠️ **ALERTA: Postura encorvada sostenida** — Endereza la espalda")
    elif smooth_pred == 1:
        alert_placeholder.warning("⚠ Postura encorvada detectada")
    else:
        alert_placeholder.empty()

    if smooth_pred is not None:
        pose_placeholder.markdown(f"## {CLASES[smooth_pred]}")
        conf_placeholder.markdown(f"Confianza suavizada: **{smooth_conf:.0%}**")

    if proba is not None:
        prob_df = pd.DataFrame({"Clase": CLASE_NAMES, "Probabilidad": proba})
        prob_bars.bar_chart(prob_df.set_index("Clase"))


def main():
    # Título
    st.markdown("""
    <h1 style='text-align: center; margin-bottom: 0.5rem;'>
        🪑 Monitor de Ergonomía + Pausas Activas
    </h1>
    <p style='text-align: center; color: #888; margin-top: 0;'>
        YOLO Pose + MLP | Detección en tiempo real
    </p>
    """, unsafe_allow_html=True)

    # Cargar modelos
    with st.spinner("Cargando modelos..."):
        mlp_model = load_model()
        yolo_model = load_yolo()

    # Estado de sesión
    init_session_state()

    # Iniciar hilo de video si no está corriendo
    if st.session_state.video_thread is None:
        thread = VideoCaptureThread()
        thread.start(mlp_model, yolo_model)
        st.session_state.video_thread = thread

    video_thread = st.session_state.video_thread

    # Layout: 2 columnas
    col_video, col_dashboard = st.columns([3, 2], gap="large")

    # Placeholders en columna dashboard
    with col_dashboard:
        st.markdown("### 📊 Dashboard de Ergonomía")

        met1, met2 = st.columns(2)
        with met1:
            metric_erguida = st.metric("✅ Postura Erguida", "00:00")
        with met2:
            metric_encorvada = st.metric("⚠️ Mala Postura", "00:00")

        alert_placeholder = st.empty()

        st.markdown("---")
        st.markdown("#### 🎯 Pose Actual")
        pose_placeholder = st.empty()
        conf_placeholder = st.empty()

        st.markdown("#### 📈 Confianza por Clase")
        prob_bars = st.empty()

        st.markdown("---")
        st.markdown("### 🧘 Pausa Activa Guiada")

        if not st.session_state.pausa_activa:
            if st.button("▶ Iniciar Pausa Activa", type="primary", use_container_width=True):
                st.session_state.pausa_activa = True
                st.session_state.pausa_step = 0
                st.session_state.pausa_start = time.time()
                st.session_state.pausa_completed = [False, False, False]
                st.rerun()
        else:
            if st.session_state.pausa_step < len(PAUSA_SEQUENCE):
                current_class = PAUSA_SEQUENCE[st.session_state.pausa_step]
                current_name = CLASES[current_class]

                st.markdown(f"#### Ejercicio {st.session_state.pausa_step + 1}/3: **{current_name}**")

                elapsed = time.time() - st.session_state.pausa_start
                progress = min(elapsed / PAUSA_DURATION, 1.0)

                prog_bar = st.progress(progress, text=f"Mantén la pose: {format_time(elapsed)} / {PAUSA_DURATION}s")

                if st.session_state.pred_buffer:
                    smooth_pred = int(np.bincount(list(st.session_state.pred_buffer)).argmax())
                    if smooth_pred == current_class:
                        status_text = "✅ ¡Correcto! Mantén la posición..."
                    else:
                        status_text = f"❌ Detectado: {CLASES[smooth_pred]}. Corrige a {current_name}."
                    st.markdown(f"**Estado:** {status_text}")

                if progress >= 1.0:
                    st.session_state.pausa_completed[st.session_state.pausa_step] = True
                    st.session_state.pausa_step += 1
                    st.session_state.pausa_start = time.time()
                    st.rerun()
            else:
                st.success("🎉 ¡Pausa Activa completada! Buen trabajo.")
                if st.button("Volver al Monitoreo", use_container_width=True):
                    st.session_state.pausa_activa = False
                    st.rerun()

        st.markdown("**Progreso:**")
        for i, cls_idx in enumerate(PAUSA_SEQUENCE):
            done = st.session_state.pausa_completed[i] if i < len(st.session_state.pausa_completed) else False
            icon = "✅" if done else "⬜"
            st.markdown(f"{icon} {CLASES[cls_idx]}")

    # Renderizar fragment de video en columna izquierda (se actualiza cada 100ms sin recargar página)
    with col_video:
        st.markdown("### 📹 Video en tiempo real")
        video_fragment(
            video_thread, metric_erguida, metric_encorvada, alert_placeholder,
            pose_placeholder, conf_placeholder, prob_bars
        )


if __name__ == "__main__":
    main()