"""
Aplicación Streamlit: Monitor de Ergonomía y Pausas Activas en tiempo real.

Uso:
    streamlit run src/app.py

Componentes:
- Columna izq: Video webcam con overlay de esqueleto y predicción
- Columna der: Dashboard con métricas, alertas y modo Pausa Activa
"""

import sys
import time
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
YOLO_MODEL = "yolo11n-pose.pt"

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
    # Moda
    values, counts = np.unique(list(buffer), return_counts=True)
    smooth_pred = int(values[np.argmax(counts)])
    smooth_conf = counts.max() / len(buffer)
    return smooth_pred, smooth_conf


def format_time(seconds):
    """Formatea segundos a MM:SS."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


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
    if "pred_buffer" not in st.session_state:
        st.session_state.pred_buffer = deque(maxlen=SMOOTH_WINDOW)
    if "time_erguida" not in st.session_state:
        st.session_state.time_erguida = 0.0
    if "time_encorvada" not in st.session_state:
        st.session_state.time_encorvada = 0.0
    if "last_frame_time" not in st.session_state:
        st.session_state.last_frame_time = time.time()
    if "pausa_activa" not in st.session_state:
        st.session_state.pausa_activa = False
    if "pausa_step" not in st.session_state:
        st.session_state.pausa_step = 0
    if "pausa_start" not in st.session_state:
        st.session_state.pausa_start = 0.0
    if "pausa_completed" not in st.session_state:
        st.session_state.pausa_completed = [False, False, False]

    # Layout: 2 columnas
    col_video, col_dashboard = st.columns([3, 2], gap="large")

    # Placeholders
    with col_video:
        st.markdown("### 📹 Video en tiempo real")
        video_placeholder = st.empty()
        pred_placeholder = st.empty()

    with col_dashboard:
        st.markdown("### 📊 Dashboard de Ergonomía")

        # Métricas principales
        met1, met2 = st.columns(2)
        with met1:
            metric_erguida = st.metric("✅ Postura Erguida", "00:00")
        with met2:
            metric_encorvada = st.metric("⚠️ Mala Postura", "00:00")

        # Alerta visual
        alert_placeholder = st.empty()

        # Predicción actual
        st.markdown("---")
        st.markdown("#### 🎯 Pose Actual")
        pose_placeholder = st.empty()
        conf_placeholder = st.empty()

        # Barras de probabilidad
        st.markdown("#### 📈 Confianza por Clase")
        prob_bars = st.empty()

        # Modo Pausa Activa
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
            # Mostrar ejercicio actual
            if st.session_state.pausa_step < len(PAUSA_SEQUENCE):
                current_class = PAUSA_SEQUENCE[st.session_state.pausa_step]
                current_name = CLASES[current_class]

                st.markdown(f"#### Ejercicio {st.session_state.pausa_step + 1}/3: **{current_name}**")

                # Progreso
                elapsed = time.time() - st.session_state.pausa_start
                progress = min(elapsed / PAUSA_DURATION, 1.0)

                prog_bar = st.progress(progress, text=f"Mantén la pose: {format_time(elapsed)} / {PAUSA_DURATION}s")

                # Verificar si se está haciendo la pose correcta (suavizada)
                # Usamos la predicción suavizada del buffer
                if st.session_state.pred_buffer:
                    smooth_pred = int(np.bincount(list(st.session_state.pred_buffer)).argmax())
                    if smooth_pred == current_class:
                        status_text = "✅ ¡Correcto! Mantén la posición..."
                    else:
                        status_text = f"❌ Detectado: {CLASES[smooth_pred]}. Corrige a {current_name}."
                    st.markdown(f"**Estado:** {status_text}")

                if progress >= 1.0:
                    # Ejercicio completado
                    st.session_state.pausa_completed[st.session_state.pausa_step] = True
                    st.session_state.pausa_step += 1
                    st.session_state.pausa_start = time.time()
                    st.rerun()

            else:
                # Pausa completada
                st.success("🎉 ¡Pausa Activa completada! Buen trabajo.")
                if st.button("Volver al Monitoreo", use_container_width=True):
                    st.session_state.pausa_activa = False
                    st.rerun()

        # Checklist de ejercicios
        st.markdown("**Progreso:**")
        for i, cls_idx in enumerate(PAUSA_SEQUENCE):
            done = st.session_state.pausa_completed[i] if i < len(st.session_state.pausa_completed) else False
            icon = "✅" if done else "⬜"
            st.markdown(f"{icon} {CLASES[cls_idx]}")

    # Loop de video (se ejecuta en cada rerun de Streamlit)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("No se pudo acceder a la webcam")
        return

    ret, frame = cap.read()
    cap.release()

    if not ret:
        st.warning("Frame vacío")
        return

    # Inferencia
    feats = extract_and_normalize(frame, conf_threshold=0.5)

    current_time = time.time()
    dt = current_time - st.session_state.last_frame_time
    st.session_state.last_frame_time = current_time

    # Acumular tiempo de postura (usando predicción suavizada)
    if feats is not None:
        pred, conf, proba = predict_pose(mlp_model, feats)

        # Suavizado
        smooth_pred, smooth_conf = smooth_prediction(
            st.session_state.pred_buffer, pred, conf
        )

        # Actualizar contadores de tiempo
        if smooth_pred is not None:
            if smooth_pred == 0:  # Erguida
                st.session_state.time_erguida += dt
            elif smooth_pred == 1:  # Encorvada
                st.session_state.time_encorvada += dt

        # Dibujar esqueleto
        kpts_xy = feats.reshape(11, 2)
        frame = draw_skeleton(frame, kpts_xy)

        # Overlay predicción en frame
        if smooth_pred is not None:
            label = CLASES[smooth_pred]
            color_bgr = tuple(int(COLORS[smooth_pred].lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
            cv2.putText(frame, f"{label} ({smooth_conf:.0%})", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color_bgr, 2)

        # Convertir BGR a RGB para Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

        # Dashboard updates
        metric_erguida.metric("✅ Postura Erguida", format_time(st.session_state.time_erguida))
        metric_encorvada.metric("⚠️ Mala Postura", format_time(st.session_state.time_encorvada))

        # Alerta visual si encorvada sostenida
        if smooth_pred == 1 and st.session_state.time_encorvada > 10:
            alert_placeholder.error("⚠️ **ALERTA: Postura encorvada sostenida** — Endereza la espalda")
        elif smooth_pred == 1:
            alert_placeholder.warning("⚠ Postura encorvada detectada")
        else:
            alert_placeholder.empty()

        # Pose actual
        if smooth_pred is not None:
            pose_placeholder.markdown(f"## {CLASES[smooth_pred]}")
            conf_placeholder.markdown(f"Confianza suavizada: **{smooth_conf:.0%}**")

        # Barras de probabilidad
        if feats is not None:
            _, _, proba = predict_pose(mlp_model, feats)
            prob_df = pd.DataFrame({
                "Clase": CLASE_NAMES,
                "Probabilidad": proba
            })
            prob_bars.bar_chart(prob_df.set_index("Clase"))

    else:
        video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
        pred_placeholder.markdown("**Sin detección de persona**")

    # Auto-refresh para video en vivo
    time.sleep(0.03)  # ~30 FPS target
    st.rerun()


if __name__ == "__main__":
    main()