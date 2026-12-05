
"""
Aplicación Streamlit: Monitor de Ergonomía y Pausas Activas en Tiempo Real.
IDÉNTICA a la versión PyQt6 en funcionalidad y UI.

Uso:
    streamlit run src/app.py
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

# Colores exactos de PyQt6
COLORS_HEX = {
    0: "#22c55e",  # Verde - Erguida
    1: "#ef4444",  # Rojo - Encorvada
    2: "#06b6d4",  # Cyan - Cuello Izq
    3: "#3b82f6",  # Azul - Cuello Der
    4: "#d946ef",  # Magenta - Brazos
    5: "#eab308",  # Amarillo - Pectoral
}

st.set_page_config(
    page_title="Monitor de Ergonomía y Pausas Activas (PyQt6 Clone)",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Estilos CSS idénticos a PyQt6 ────────────────────────────────

st.markdown("""
<style>
/* Fondo principal */
[data-testid="stAppViewContainer"] {
    background: #141416;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #1c1c21;
    border-right: 1px solid #2e2e36;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #1c1c21;
    border: 1px solid #2e2e36;
    border-radius: 10px;
    padding: 8px;
}

/* Botones */
div.stButton > button {
    background: #2b2b34;
    color: #f3f4f6;
    border: 1px solid #3f3f46;
    border-radius: 6px;
    padding: 7px 12px;
    font-weight: 600;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
div.stButton > button:hover {
    background: #383844;
}
div.stButton > button[kind="primary"] {
    background: #2563eb;
    border-color: #3b82f6;
}
div.stButton > button[kind="primary"]:hover {
    background: #1d4ed8;
}

/* Progress bars */
div.stProgress > div > div {
    border-radius: 3px;
}

/* Métricas */
[data-testid="stMetric"] {
    background: #1c1c21;
    border: 1px solid #2e2e36;
    border-radius: 10px;
    padding: 10px 8px;
}

/* Labels */
p, span, label {
    color: #f3f4f6;
    font-family: "Segoe UI", sans-serif;
}

/* Headers */
h1, h2, h3 {
    color: #f3f4f6;
    font-family: "Segoe UI", sans-serif;
}

/* Tabs */
[data-baseweb="tab-list"] {
    background: #1c1c21;
    border-radius: 10px;
    padding: 4px;
}
[data-baseweb="tab"] {
    color: #9ca3af;
    font-family: "Segoe UI", sans-serif;
    font-weight: 600;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: #2563eb;
    color: white;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# ── Imports y configuración ────────────────────────────────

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

# Colores exactos de PyQt6
COLORS_HEX = {
    0: "#22c55e",  # Verde - Erguida
    1: "#ef4444",  # Rojo - Encorvada
    2: "#06b6d4",  # Cyan - Cuello Izq
    3: "#3b82f6",  # Azul - Cuello Der
    4: "#d946ef",  # Magenta - Brazos
    5: "#eab308",  # Amarillo - Pectoral
}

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

@st.cache_resource
def get_stream_manager() -> VideoStreamManager:
    return VideoStreamManager(load_mlp_model(), load_yolo_pose())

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

if camera_enabled != st.session_state.camera_enabled:
    st.session_state.camera_enabled = camera_enabled
    st.session_state.camera_started = False

if camera_index != st.session_state.camera_index:
    st.session_state.camera_index = camera_index
    st.session_state.camera_started = False
    st.rerun()

if camera_enabled and not st.session_state.camera_started:
    with st.spinner(f"Iniciando cámara {camera_index}..."):
        try:
            stream_manager.start(camera_index=camera_index)
            st.session_state.camera_started = True
            mjpeg_url = stream_manager.ensure_mjpeg_server()
            st.session_state.mjpeg_url = mjpeg_url
            st.toast(f"Cámara {camera_index} iniciada", icon="✅")
        except Exception as e:
            st.error(f"Error iniciando cámara: {e}")
            st.session_state.camera_enabled = False
            st.session_state.camera_started = False
            st.rerun()

if not camera_enabled and st.session_state.camera_started:
    stream_manager.stop()
    st.session_state.camera_started = False
    st.session_state.mjpeg_url = None
    st.toast("Cámara detenida", icon="⏹️")
    st.rerun()

# ── UI Principal ────────────────────────────────────────────────

st.title("🪑 Monitor de Ergonomía y Pausas Activas")
st.caption("Detección en tiempo real con YOLO11-Pose + MLP (6 posturas) · Clon exacto de PyQt6")

# ── Layout: Video + Dashboard ──────────────────────────────────

col_video, col_dashboard = st.columns([1.2, 1], gap="large")

with col_video:
    st.subheader("📹 Video en tiempo real")
    
    if camera_enabled and st.session_state.camera_started and st.session_state.mjpeg_url:
        mjpeg_url = st.session_state.mjpeg_url
        st.markdown(
            f'<img src="{mjpeg_url}?t={int(time.time()*1000)}" '
            'alt="Video en vivo con esqueleto" '
            'style="width: 100%; height: auto; border-radius: 8px; background: #111; border: 1px solid #333;" />',
            unsafe_allow_html=True,
        )
        st.caption("Stream MJPEG en vivo · 30 FPS · Esqueleto + Pose detectada")
    elif camera_enabled and not st.session_state.camera_started:
        st.info("Iniciando cámara...", icon="⏳")
    elif camera_enabled:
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

# ── Panel de telemetría (fragment 30 FPS = 33ms) ───────────────

@st.fragment(run_every=0.033)
def live_telemetry_panel() -> None:
    """Actualiza métricas, alertas y controles a 30 FPS."""
    tracker = stream_manager.get_tracker_snapshot()

    if st.session_state.camera_enabled and st.session_state.camera_started:
        _, smooth_pred, smooth_conf, proba, fps, camera_error = stream_manager.get_latest()
    else:
        smooth_pred = None
        smooth_conf = 0.0
        proba = None
        fps = 0.0
        camera_error = None

    # ── Banner de alerta (idéntico a PyQt6) ────────────────────
    alert_container = st.empty()

    if not st.session_state.camera_enabled:
        alert_container.info(
            "Esperando detección estable frente a la cámara...",
            icon="ℹ️",
        )
    elif camera_error:
        alert_container.error(camera_error, icon="📷")
    elif tracker.pausa_activa:
        if tracker.pausa_finished:
            alert_container.success(
                "¡Pausa Activa completada! Excelente trabajo.",
                icon="✅",
            )
        elif tracker.pausa_paused:
            alert_container.warning(
                "Pausa activa en espera. Presiona Reanudar cuando estés listo.",
                icon="⏸️",
            )
        else:
            target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
            target_name = CLASE_LABELS[target_cls]
            alert_container.info(
                f"Ejercicio {tracker.pausa_step + 1} de {len(PAUSA_SEQUENCE)}: "
                f"{target_name} ({tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s)",
                icon="🏃",
            )
    else:
        if smooth_pred == 1 and tracker.slouch_streak >= 10:
            alert_container.error(
                f"ALERTA: Postura encorvada sostenida ({tracker.slouch_streak:.0f}s). Endereza la espalda.",
                icon="🚨",
            )
        elif smooth_pred == 1:
            alert_container.warning(
                f"Atención: Postura encorvada ({tracker.slouch_streak:.1f}s)",
                icon="⚠️",
            )
        elif smooth_pred == 0:
            alert_container.success(
                "Postura erguida correcta",
                icon="✅",
            )
        else:
            alert_container.info(
                "Esperando detección estable frente a la cámara...",
                icon="ℹ️",
            )

    # ── KPIs (idénticos a PyQt6) ───────────────────────────────
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("🟢 Postura erguida", format_time(tracker.time_erguida), border=True)
    kpi2.metric("🔴 Mala postura", format_time(tracker.time_encorvada), border=True)
    kpi3.metric("💙 Salud postural", f"{tracker.healthy_ratio:.0f}%", border=True)

    # ── Pose detectada (idéntico a PyQt6) ──────────────────────
    with st.container(border=True):
        st.markdown("**Pose detectada**")
        if smooth_pred is not None:
            st.markdown(f"### {CLASE_LABELS[smooth_pred]}")
            st.caption(
                f"Clase: `{CLASES[smooth_pred]}` · Confianza: {smooth_conf:.0%} · FPS: {fps:.1f}"
            )
        else:
            st.markdown("### Sin detección estable")
            st.caption(f"Confianza: {smooth_conf:.0%} (umbral {conf_threshold:.0%}) · FPS: {fps:.1f}")

    # ── Probabilidad por clase (6 barras con %) ────────────────
    with st.container(border=True):
        st.markdown("**Probabilidad por clase**")
        for i in range(N_CLASES):
            val = float(proba[i]) if proba is not None else 0.0
            val = max(0.0, min(1.0, val))

            col_name, col_bar, col_pct = st.columns([0.4, 0.5, 0.1])
            with col_name:
                st.markdown(
                    f'<span style="color: {COLORS_HEX[i]}; font-weight: 600; font-size: 13px;">{CLASE_LABELS[i]}</span>',
                    unsafe_allow_html=True,
                )
            with col_bar:
                st.progress(val, text="")
            with col_pct:
                st.markdown(
                    f'<span style="text-align: right; font-size: 12px; color: #9ca3af;">{val:.0%}</span>',
                    unsafe_allow_html=True,
                )

    # ── Pausa Activa Guiada (IDÉNTICA a PyQt6) ─────────────────
    with st.container(border=True):
        st.markdown("### Pausa activa guiada (5s sostenidos por ejercicio)")

        if not tracker.pausa_activa:
            st.caption(
                "Presiona Iniciar para comenzar los 4 estiramientos."
            )
            if st.button(
                "Iniciar pausa activa",
                type="primary",
                use_container_width=True,
                key="btn_start_pausa",
            ):
                stream_manager.start_pausa()
                st.rerun(scope="fragment")
        else:
            if not tracker.pausa_finished and tracker.pausa_step < len(PAUSA_SEQUENCE):
                target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
                target_name = CLASE_LABELS[target_cls]

                # Info del ejercicio
                st.markdown(f"**Ejercicio {tracker.pausa_step + 1} de {len(PAUSA_SEQUENCE)}: {target_name}**")
                st.caption(CLASE_HINTS[target_cls])

                # Barra de progreso con formato "X.Xs / 5s"
                pct = int(min(tracker.pausa_hold_elapsed / PAUSA_DURATION_SEC, 1.0) * 100)
                st.progress(
                    pct,
                    text=f"{tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s"
                )

                # Feedback dinámico
                if tracker.pausa_paused:
                    st.info("En pausa.", icon="⏸️")
                elif smooth_pred == target_cls:
                    st.success(
                        f"Correcto: sosteniendo {target_name}...",
                        icon="✅",
                    )
                elif smooth_pred is not None:
                    st.warning(
                        f"Detectado: {CLASE_LABELS[smooth_pred]}. Corrige a {target_name}.",
                        icon="⚠️",
                    )
                else:
                    st.info(f"Adopta la pose: {target_name}", icon="ℹ️")
            else:
                st.progress(1.0, text="5.0s / 5s (Completado)")

            # Controles (idénticos a PyQt6)
            col_p1, col_p2, col_p3, col_p4 = st.columns(4)
            with col_p1:
                if not tracker.pausa_finished:
                    if st.button(
                        "Reanudar" if tracker.pausa_paused else "Pausar",
                        use_container_width=True,
                        key="btn_toggle_pause",
                    ):
                        stream_manager.toggle_pause_pausa()
                        st.rerun(scope="fragment")
            with col_p2:
                if not tracker.pausa_finished:
                    if st.button("Saltar", use_container_width=True, key="btn_skip"):
                        stream_manager.skip_step()
                        st.rerun(scope="fragment")
            with col_p3:
                if st.button(
                    "Repetir" if tracker.pausa_finished else "Detener",
                    type="primary" if tracker.pausa_finished else "secondary",
                    use_container_width=True,
                    key="btn_repeat_stop",
                ):
                    if tracker.pausa_finished:
                        stream_manager.start_pausa()
                    else:
                        stream_manager.stop_pausa()
                    st.rerun(scope="fragment")

            # Indicadores de pasos (4 labels con estilo dinámico)
            step_cols = st.columns(4)
            for idx, cls_id in enumerate(PAUSA_SEQUENCE):
                done = tracker.pausa_completed[idx]
                is_current = (not tracker.pausa_finished) and (idx == tracker.pausa_step)

                if done:
                    bg, color = "#14532d", "#bbf7d0"
                elif is_current:
                    bg, color = "#1e3a8a", "#dbeafe"
                else:
                    bg, color = "#262626", "#9ca3af"

                st.markdown(
                    f'<div style="background: {bg}; color: {color}; padding: 4px; '
                    f'border-radius: 4px; text-align: center; font-size: 11px;">'
                    f'{"✅" if done else ("▶" if is_current else "•")} {CLASES[cls_id][:10]}</div>',
                    unsafe_allow_html=True,
                )

# ── Llamada al panel en el dashboard ──────────────────────────

with col_dashboard:
    live_telemetry_panel()

# ── Footer ────────────────────────────────────────────────────

st.divider()
st.caption(
    "💡 **Tip:** Mantente a ~1m de la cámara, con buena iluminación frontal. "
    "Repo: [github.com/danielc1304/proyecto-vision-pose](https://github.com/danielc1304/proyecto-vision-pose)"
)
