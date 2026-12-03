"""
Aplicación Streamlit: Monitor de Ergonomía y Pausas Activas en Tiempo Real.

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

st.set_page_config(
    page_title="Monitor de ergonomía y pausas activas",
    page_icon=":material/accessibility_new:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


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


def init_session_state() -> None:
    st.session_state.setdefault("camera_started_once", False)
    st.session_state.setdefault("active_camera_index", 0)
    st.session_state.setdefault("camera_enabled", os.environ.get("DISABLE_CAMERA") != "1")


init_session_state()

st.title("Monitor de ergonomía y pausas activas")
st.caption("Detección en tiempo real con YOLO11-Pose y clasificador MLP de 6 posturas")

with st.sidebar:
    st.subheader("Configuración")
    camera_enabled = st.toggle(
        "Cámara activa",
        key="camera_enabled",
        help="Activa o pausa la captura de video desde la webcam.",
    )
    camera_index = int(
        st.number_input(
            "Índice de cámara",
            min_value=0,
            max_value=5,
            value=0,
            step=1,
            key="camera_index_input",
        )
    )
    conf_threshold = float(
        st.slider(
            "Umbral de confianza",
            min_value=0.35,
            max_value=0.90,
            value=DEFAULT_CONF_THRESHOLD,
            step=0.05,
            key="conf_threshold_slider",
        )
    )
    slouch_alert_sec = float(
        st.slider(
            "Alerta por encorvamiento continuo (s)",
            min_value=5,
            max_value=30,
            value=int(DEFAULT_SLOUCH_ALERT_SEC),
            step=1,
            key="slouch_alert_slider",
        )
    )

    if st.button("Reconectar cámara", icon=":material/refresh:", width="stretch", key="btn_reconnect_cam"):
        st.session_state.camera_started_once = False

    if st.button("Reiniciar métricas", icon=":material/restart_alt:", width="stretch", key="btn_reset_metrics"):
        get_stream_manager().reset_metrics()

    st.divider()
    st.caption(f"Aceleración: {get_compute_device_label()}")
    st.caption(f"Modelo: {MODEL_PATH.name}")

with st.spinner("Cargando modelos de visión y postura..."):
    stream_manager = get_stream_manager()

st.session_state["tracker"] = stream_manager.tracker
stream_manager.set_conf_threshold(conf_threshold)

if camera_enabled:
    if not st.session_state.camera_started_once or st.session_state.active_camera_index != camera_index:
        stream_manager.start(camera_index=camera_index)
        st.session_state.camera_started_once = True
        st.session_state.active_camera_index = camera_index
else:
    if stream_manager.is_running:
        stream_manager.stop()
    st.session_state.camera_started_once = False


@st.fragment(run_every=0.6)
def live_telemetry_panel() -> None:
    """Actualiza métricas, alertas y controles sin saturar la UI ni recargar el video."""
    tracker = stream_manager.get_tracker_snapshot()

    if st.session_state.camera_enabled:
        _, smooth_pred, smooth_conf, proba, fps, camera_error = stream_manager.get_latest()
    else:
        smooth_pred = None
        smooth_conf = 0.0
        proba = None
        fps = 0.0
        camera_error = None

    # Banner de estado / alerta
    if not st.session_state.camera_enabled:
        st.info(
            "La captura de cámara está pausada. Actívala en la barra lateral para iniciar el monitoreo.",
            title="Cámara pausada",
            icon=":material/videocam_off:",
        )
    elif camera_error:
        st.error(camera_error, title="Error de cámara", icon=":material/videocam_off:")
    elif tracker.pausa_activa:
        if tracker.pausa_finished:
            st.success(
                "Completaste los 4 ejercicios de estiramiento.",
                title="Pausa activa completada",
                icon=":material/check_circle:",
            )
        elif tracker.pausa_paused:
            st.warning(
                "Pausa activa en espera. Presiona Reanudar cuando estés listo.",
                title="Ejercicio pausado",
                icon=":material/pause_circle:",
            )
        else:
            target_cls = PAUSA_SEQUENCE[tracker.pausa_step]
            st.info(
                f"Ejercicio {tracker.pausa_step + 1} de {len(PAUSA_SEQUENCE)}: "
                f"{CLASE_LABELS[target_cls]} ({tracker.pausa_hold_elapsed:.1f}s / {PAUSA_DURATION_SEC:.0f}s).",
                title="Pausa activa guiada",
                icon=":material/self_improvement:",
            )
    else:
        if smooth_pred == 1 and tracker.slouch_streak >= slouch_alert_sec:
            st.error(
                f"Llevas {tracker.slouch_streak:.0f} s encorvado de forma continua. Endereza la espalda y alinea la cabeza.",
                title="Alerta de postura encorvada sostenida",
                icon=":material/warning:",
            )
        elif smooth_pred == 1:
            st.warning(
                f"Postura encorvada detectada ({tracker.slouch_streak:.1f} s continuos). Corrige tu espalda.",
                title="Atención postural",
                icon=":material/error:",
            )
        elif smooth_pred == 0:
            st.success(
                "Espalda recta y cabeza alineada sobre los hombros.",
                title="Postura erguida correcta",
                icon=":material/check_circle:",
            )
        else:
            st.info(
                "Ubícate frente a la cámara con buena iluminación frontal para estabilizar la detección.",
                title="Esperando detección estable",
                icon=":material/visibility:",
            )

    m1, m2, m3 = st.columns(3)
    m1.metric("Postura erguida", format_time(tracker.time_erguida), border=True, height="stretch")
    m2.metric("Mala postura", format_time(tracker.time_encorvada), border=True, height="stretch")
    m3.metric("Salud postural", f"{tracker.healthy_ratio:.0f}%", border=True, height="stretch")

    with st.container(border=True):
        st.markdown("**Comando / postura reconocida**")
        if smooth_pred is not None:
            st.subheader(CLASE_LABELS[smooth_pred])
            st.caption(
                f"Clase: `{CLASES[smooth_pred]}` · Confianza: {smooth_conf:.0%} · Captura: {fps:.1f} FPS"
            )
        else:
            st.subheader("Sin detección estable")
            st.caption(f"Confianza actual: {smooth_conf:.0%} (umbral {conf_threshold:.0%}) · Captura: {fps:.1f} FPS")

    with st.container(border=True):
        st.markdown("**Probabilidad por clase**")
        for i in range(N_CLASES):
            val = float(proba[i]) if proba is not None else 0.0
            val = max(0.0, min(1.0, val))
            st.progress(val, text=f"{CLASE_LABELS[i]}: {val:.0%}")

    # Módulo de Pausa Activa Guiada
    with st.container(border=True):
        st.subheader("Pausa activa guiada")

        if not tracker.pausa_activa:
            st.caption(
                "Rutina de 4 estiramientos (5 segundos sostenidos cada uno). "
                "La barra avanza únicamente mientras mantienes la pose objetivo."
            )
            if st.button(
                "Iniciar pausa activa",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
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
                    st.info("Progreso pausado manualmente.", icon=":material/pause:")
                elif smooth_pred == target_cls:
                    st.success(
                        f"Pose correcta detectada ({smooth_conf:.0%}). Mantén la posición.",
                        icon=":material/check_circle:",
                    )
                elif smooth_pred is not None:
                    st.warning(
                        f"Detectado: {CLASE_LABELS[smooth_pred]}. Corrige hacia {target_label}.",
                        icon=":material/sync_problem:",
                    )
                else:
                    st.info(
                        f"Esperando postura: {target_label}.",
                        icon=":material/accessibility_new:",
                    )
            else:
                st.progress(1.0, text="Rutina completada (4 / 4 ejercicios)")

            with st.container(horizontal=True):
                if not tracker.pausa_finished:
                    pause_label = "Reanudar" if tracker.pausa_paused else "Pausar"
                    pause_icon = ":material/play_arrow:" if tracker.pausa_paused else ":material/pause:"
                    if st.button(pause_label, icon=pause_icon, key="btn_toggle_pause"):
                        stream_manager.toggle_pause_pausa()
                        st.rerun(scope="fragment")

                    if st.button("Saltar ejercicio", icon=":material/skip_next:", key="btn_skip_pausa"):
                        stream_manager.skip_step()
                        st.rerun(scope="fragment")
                else:
                    if st.button("Repetir pausa activa", type="primary", icon=":material/replay:", key="btn_repeat_pausa"):
                        stream_manager.start_pausa()
                        st.rerun(scope="fragment")

                if st.button("Volver al monitoreo", icon=":material/stop:", key="btn_stop_pausa"):
                    stream_manager.stop_pausa()
                    st.rerun(scope="fragment")

            step_cols = st.columns(len(PAUSA_SEQUENCE))
            for idx, cls_id in enumerate(PAUSA_SEQUENCE):
                done = tracker.pausa_completed[idx]
                is_current = (not tracker.pausa_finished) and (idx == tracker.pausa_step)
                with step_cols[idx].container(border=True, height="stretch"):
                    if done:
                        st.markdown(f":material/check_circle: **{CLASE_LABELS[cls_id]}**")
                        st.caption("Completado (5s)")
                    elif is_current:
                        st.markdown(f":material/timer: **{CLASE_LABELS[cls_id]}**")
                        st.caption(f"En curso: {tracker.pausa_hold_elapsed:.1f}s / 5s")
                    else:
                        st.markdown(f":material/radio_button_unchecked: {CLASE_LABELS[cls_id]}")
                        st.caption("Pendiente")


col_video, col_dashboard = st.columns([1.15, 1], gap="medium")

with col_video:
    with st.container(border=True):
        st.subheader("Video en tiempo real")
        if camera_enabled and stream_manager.is_running:
            mjpeg_url = stream_manager.ensure_mjpeg_server()
            st.html(
                f'<img src="{mjpeg_url}?cam={camera_index}" '
                'alt="Transmisión de video en vivo con esqueleto de keypoints y postura detectada" '
                'style="width: 100%; height: auto; border-radius: 8px; display: block; background: #111;" />'
            )
            st.caption("Stream MJPEG en vivo independiente de los reruns de Streamlit.")
        elif camera_enabled:
            _, _, _, _, _, cam_err = stream_manager.get_latest()
            st.error(
                cam_err or "No se pudo iniciar la cámara.",
                title="Cámara no disponible",
                icon=":material/videocam_off:",
            )
        else:
            st.info(
                "Cámara desactivada. Activa 'Cámara activa' en la barra lateral.",
                title="Vista previa pausada",
                icon=":material/videocam_off:",
            )

with col_dashboard:
    live_telemetry_panel()
