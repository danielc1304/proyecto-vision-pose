"""
Aplicación Streamlit: Monitor de Ergonomía y Pausas Activas en Tiempo Real.

Uso:
    streamlit run src/app.py

Mejoras:
- Ciclo de vida de cámara robusto (start/stop en session_state)
- MJPEG stream estable con reconexión automática
- Manejo de errores de cámara mejorado
- Configuración de dispositivo (CPU/GPU) visible
"""

import os
from pathlib import Path
import sys
import time

import joblib
import streamlit as st
import torch

SRC_DIR = Path(__file__).resolve().parent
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
    VideoStreamManager,
    format_time,
    get_compute_device_label,
    warmup_yolo_model,
)
from utils_pose import get_pose_model  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "modelos" / "clasificador_mlp_v2.joblib"

st.set_page_config(
    page_title="Monitor de ergonomía y pausas activas",
    page_icon=":material/accessibility_new:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Carga de modelos (cacheados) ────────────────────────────────

@st.cache_resource
def load_mlp_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {MODEL_PATH}. "
            "Ejecuta src/entrenar_mlp_v2.py primero."
        )
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_yolo_pose():
    model = get_pose_model()
    if torch.cuda.is_available():
        model.model.half()
        warmup_yolo_model(model)
    return model

# ── Estado de sesión ────────────────────────────────────────────

def init_session_state() -> None:
    defaults = {
        "camera_enabled": False,
        "camera_started": False,
        "camera_index": 0,
        "stream_manager": None,
        "mjpeg_url": None,
        "last_frame_time": 0.0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

init_session_state()

# ── Cargar modelos y crear stream manager ───────────────────────

@st.cache_resource
def get_stream_manager() -> VideoStreamManager:
    return VideoStreamManager(load_mlp_model(), load_yolo_pose())

# ── Cargar modelos y crear stream manager ───────────────────────

with st.spinner("Cargando modelos de visión y postura..."):
    stream_manager = get_stream_manager()

# ── Sidebar: Configuración ──────────────────────────────────────

st.sidebar.header("⚙️ Configuración")

camera_enabled = st.sidebar.toggle(
    "📷 Cámara activa",
    value=st.session_state.camera_enabled,
    key="camera_enabled_toggle",
    help="Activa o pausa la captura de video desde la webcam.",
)

camera_index = st.sidebar.number_input(
    "Índice de cámara",
    min_value=0,
    max_value=5,
    value=st.session_state.camera_index,
    step=1,
    key="camera_index_input",
)
st.session_state.camera_index = camera_index

conf_threshold = st.sidebar.slider(
    "Umbral de confianza",
    min_value=0.30,
    max_value=0.90,
    value=0.55,
    step=0.05,
    key="conf_threshold_slider",
)

slouch_alert_sec = st.sidebar.slider(
    "Alerta encorvamiento continuo (s)",
    min_value=5,
    max_value=30,
    value=10,
    step=1,
    key="slouch_alert_slider",
)

col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button("🔄 Reconectar cámara", use_container_width=True, key="btn_reconnect"):
        st.session_state.camera_started = False
        st.rerun()
with col_btn2:
    if st.button("🔁 Reiniciar métricas", use_container_width=True, key="btn_reset_metrics"):
        stream_manager.reset_metrics()
        st.toast("Métricas reiniciadas")

st.sidebar.divider()
st.sidebar.caption(f"🖥️ Dispositivo: {get_compute_device_label()}")
st.sidebar.caption(f"📦 Modelo: {MODEL_PATH.name}")

# ── Aplicar configuración al stream manager ─────────────────────

stream_manager.set_conf_threshold(conf_threshold)

# ── Gestión de ciclo de vida de la cámara ──────────────────────

# Detectar cambios en cámara habilitada
if camera_enabled != st.session_state.camera_enabled:
    st.session_state.camera_enabled = camera_enabled
    st.session_state.camera_started = False  # forzar reinicio

# Detectar cambio de índice de cámara
if camera_index != st.session_state.camera_index:
    st.session_state.camera_index = camera_index
    st.session_state.camera_started = False
    st.rerun()

# Iniciar cámara si está habilitada y no iniciada
if camera_enabled and not st.session_state.camera_started:
    with st.spinner(f"Iniciando cámara {camera_index}..."):
        try:
            stream_manager.start(camera_index=camera_index)
            st.session_state.camera_started = True
            # Obtener URL MJPEG
            mjpeg_url = stream_manager.ensure_mjpeg_server()
            st.session_state.mjpeg_url = mjpeg_url
            st.toast(f"Cámara {camera_index} iniciada", icon="✅")
        except Exception as e:
            st.error(f"Error iniciando cámara: {e}")
            st.session_state.camera_enabled = False
            st.session_state.camera_started = False
            st.rerun()

# Detener cámara si se deshabilita
if not camera_enabled and st.session_state.camera_started:
    stream_manager.stop()
    st.session_state.camera_started = False
    st.session_state.mjpeg_url = None
    st.toast("Cámara detenida", icon="⏹️")
    st.rerun()

# ── UI Principal ────────────────────────────────────────────────

st.title("🪑 Monitor de Ergonomía y Pausas Activas")
st.caption("Detección en tiempo real con YOLO11-Pose + MLP (6 posturas)")

# ── Layout: Video + Dashboard ──────────────────────────────────

col_video, col_dashboard = st.columns([1.2, 1], gap="large")

with col_video:
    st.subheader("📹 Video en tiempo real")
    
    if camera_enabled and st.session_state.camera_started and st.session_state.mjpeg_url:
        # Mostrar stream MJPEG
        mjpeg_url = st.session_state.mjpeg_url
        st.markdown(
            f'<img src="{mjpeg_url}?t={int(time.time()*1000)}" '
            'alt="Video en vivo con esqueleto" '
            'style="width: 100%; height: auto; border-radius: 8px; background: #111;" />',
            unsafe_allow_html=True,
        )
        st.caption("Stream MJPEG en vivo · Se actualiza automáticamente")
    elif camera_enabled and not st.session_state.camera_started:
        st.info("Iniciando cámara...", icon="⏳")
    elif camera_enabled:
        # Error de cámara
        _, _, _, _, _, cam_err = stream_manager.get_latest()
        if cam_err:
            st.error(cam_err, icon="📷")
        else:
            st.warning("Cámara iniciando...", icon="⏳")
    else:
        st.info(
            "Cámara desactivada. Activa 'Cámara activa' en la barra lateral.",
            icon="📷",
        )

with col_dashboard:
    # Panel de telemetría en vivo (se actualiza con fragment)
    live_telemetry_panel()

# ── Panel de telemetría (fragment que se actualiza cada 500ms) ───

@st.fragment(run_every=0.5)
def live_telemetry_panel() -> None:
    """Actualiza métricas, alertas y controles sin recargar el video."""
    tracker = stream_manager.get_tracker_snapshot()

    if st.session_state.camera_enabled and st.session_state.camera_started:
        _, smooth_pred, smooth_conf, proba, fps, camera_error = stream_manager.get_latest()
    else:
        smooth_pred = None
        smooth_conf = 0.0
        proba = None
        fps = 0.0
        camera_error = None

    # ── Banner de estado / alerta ──────────────────────────────
    if not st.session_state.camera_enabled:
        st.info(
            "La captura de cámara está pausada. Actívala en la barra lateral.",
            icon="📷",
        )
    elif camera_error:
        st.error(camera_error, icon="📷")
    elif tracker.pausa_activa:
        if tracker.pausa_finished:
            st.success(
                "¡Completaste los 4 ejercicios de estiramiento!",
                icon="✅",
            )
        elif tracker.pausa_paused:
            st.warning(
                "Pausa activa en espera. Presiona Reanudar cuando estés listo.",
                icon="⏸️",
            )
        else:
            target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
            st.info(
                f"Ejercicio {tracker.pausa_step + 1} de {len(PAUSA_SEQUENCE)}: "
                f"{CLASE_LABELS[target_cls]} ({tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s).",
                icon="🏃",
            )
    else:
        if smooth_pred == 1 and tracker.slouch_streak >= 10:
            st.error(
                f"Llevas {tracker.slouch_streak:.0f} s encorvado de forma continua. "
                "Endereza la espalda y alinea la cabeza.",
                icon="⚠️",
            )
        elif smooth_pred == 1:
            st.warning(
                f"Postura encorvada detectada ({tracker.slouch_streak:.1f} s continuos). Corrige tu espalda.",
                icon="⚠️",
            )
        elif smooth_pred == 0:
            st.success(
                "Espalda recta y cabeza alineada sobre los hombros.",
                icon="✅",
            )
        else:
            st.info(
                "Ubícate frente a la cámara con buena iluminación frontal.",
                icon="👁️",
            )

    # ── KPIs ───────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("🟢 Erguida", format_time(tracker.time_erguida), border=True)
    m2.metric("🔴 Encorvada", format_time(tracker.time_encorvada), border=True)
    m3.metric("💚 Salud", f"{tracker.healthy_ratio:.0f}%", border=True)

    # ── Postura detectada ──────────────────────────────────────
    with st.container(border=True):
        st.markdown("**🎯 Postura detectada**")
        if smooth_pred is not None:
            st.subheader(CLASE_LABELS[smooth_pred])
            st.caption(
                f"Clase: `{CLASES[smooth_pred]}` · Confianza: {smooth_conf:.0%} · {fps:.1f} FPS"
            )
        else:
            st.subheader("Sin detección estable")
            st.caption(f"Confianza: {smooth_conf:.0%} (umbral {conf_threshold:.0%}) · {fps:.1f} FPS")

    # ── Barras de probabilidad ────────────────────────────────
    with st.container(border=True):
        st.markdown("**📊 Probabilidad por clase**")
        for i in range(N_CLASES):
            val = float(proba[i]) if proba is not None else 0.0
            val = max(0.0, min(1.0, val))
            st.progress(val, text=f"{CLASE_LABELS[i]}: {val:.0%}")

    # ── Pausa Activa Guiada ───────────────────────────────────
    with st.container(border=True):
        st.subheader("🏃 Pausa activa guiada")

        if not tracker.pausa_activa:
            st.caption(
                "Rutina de 4 estiramientos (5 s c/u). "
                "La barra avanza solo mientras mantienes la pose objetivo."
            )
            if st.button(
                "▶️ Iniciar pausa activa",
                type="primary",
                use_container_width=True,
                key="btn_start_pausa",
            ):
                stream_manager.start_pausa()
                st.rerun(scope="fragment")
        else:
            if not tracker.pausa_finished and tracker.pausa_step < len(PAUSA_SEQUENCE):
                target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
                target_label = CLASE_LABELS[target_cls]
                st.markdown(f"**Ejercicio {tracker.pausa_step + 1} de {len(PAUSA_SEQUENCE)}: {target_label}**")
                st.caption(CLASE_HINTS[target_cls])

                progress_ratio = min(tracker.pausa_hold_elapsed / PAUSA_DURATION_SEC, 1.0)
                st.progress(
                    progress_ratio,
                    text=f"Pose sostenida: {tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s",
                )

                if tracker.pausa_paused:
                    st.info("Progreso pausado.", icon="⏸️")
                elif smooth_pred == target_cls:
                    st.success(
                        f"Pose correcta ({smooth_conf:.0%}). Mantén la posición.",
                        icon="✅",
                    )
                elif smooth_pred is not None:
                    st.warning(
                        f"Detectado: {CLASE_LABELS[smooth_pred]}. Corrige hacia {target_label}.",
                        icon="⚠️",
                    )
                else:
                    st.info(f"Esperando postura: {target_label}.", icon="👁️")
            else:
                st.progress(1.0, text="Rutina completada (4/4 ejercicios)")

            # Controles de pausa activa
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                if not tracker.pausa_finished:
                    pause_label = "▶️ Reanudar" if tracker.pausa_paused else "⏸️ Pausar"
                    if st.button(pause_label, use_container_width=True, key="btn_toggle_pause"):
                        stream_manager.toggle_pause_pausa()
                        st.rerun(scope="fragment")
            with col_p2:
                if not tracker.pausa_finished:
                    if st.button("⏭️ Saltar", use_container_width=True, key="btn_skip"):
                        stream_manager.skip_step()
                        st.rerun(scope="fragment")
            with col_p3:
                if st.button("🔁 Repetir" if tracker.pausa_finished else "⏹️ Detener", 
                             type="primary" if tracker.pausa_finished else "secondary",
                             use_container_width=True, key="btn_stop_pause"):
                    if tracker.pausa_finished:
                        stream_manager.start_pausa()
                    else:
                        stream_manager.stop_pausa()
                    st.rerun(scope="fragment")

            # Indicadores de pasos
            step_cols = st.columns(len(PAUSA_SEQUENCE))
            for idx, cls_id in enumerate(PAUSA_SEQUENCE):
                done = tracker.pausa_completed[idx]
                is_current = (not tracker.pausa_finished) and (idx == tracker.pausa_step)
                with step_cols[idx].container(border=True):
                    if done:
                        st.markdown(f"✅ **{CLASE_LABELS[cls_id]}**")
                        st.caption("Completado (5s)")
                    elif is_current:
                        st.markdown(f"⏱️ **{CLASE_LABELS[cls_id]}**")
                        st.caption(f"En curso: {tracker.pausa_hold_elapsed:.1f}s / 5s")
                    else:
                        st.markdown(f"⭘ {CLASE_LABELS[cls_id]}")
                        st.caption("Pendiente")


# ── Footer ────────────────────────────────────────────────────

st.divider()
st.caption(
    "💡 **Tip:** Mantente a ~1m de la cámara, con buena iluminación frontal. "
    "Repo: [github.com/danielc1304/proyecto-vision-pose](https://github.com/danielc1304/proyecto-vision-pose)"
)
