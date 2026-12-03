"""Pruebas unitarias de lógica postural y de interfaz Streamlit (AppTest)."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pose_monitor import (  # noqa: E402
    PAUSA_DURATION_SEC,
    PAUSA_SEQUENCE,
    ErgonomicsTracker,
    PoseSmoother,
)


class TestPoseSmoother(unittest.TestCase):
    def test_smoothing_and_threshold(self):
        smoother = PoseSmoother(window=3, max_missed=1)
        p_erguida = np.array([0.9, 0.05, 0.02, 0.01, 0.01, 0.01])
        pred, conf, avg = smoother.update(p_erguida, conf_threshold=0.55)
        self.assertEqual(pred, 0)
        self.assertGreater(conf, 0.85)
        self.assertEqual(avg.shape, (6,))

        # Una predicción ambigua que baja el promedio bajo el umbral devuelve None
        p_ambigua = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
        smoother.update(p_ambigua, conf_threshold=0.55)
        pred2, conf2, _ = smoother.update(p_ambigua, conf_threshold=0.55)
        self.assertIsNone(pred2)
        self.assertLess(conf2, 0.55)

    def test_missed_frames_clear_buffer(self):
        smoother = PoseSmoother(window=3, max_missed=1)
        p_cuello = np.array([0.0, 0.0, 0.95, 0.05, 0.0, 0.0])
        pred, _, _ = smoother.update(p_cuello, conf_threshold=0.55)
        self.assertEqual(pred, 2)

        # 1 frame perdido mantiene suavizado
        pred_1, _, _ = smoother.update(None, conf_threshold=0.55)
        self.assertEqual(pred_1, 2)

        # 2do frame perdido limpia el buffer
        pred_2, conf_2, avg_2 = smoother.update(None, conf_threshold=0.55)
        self.assertIsNone(pred_2)
        self.assertEqual(conf_2, 0.0)
        self.assertIsNone(avg_2)


class TestErgonomicsTracker(unittest.TestCase):
    def test_monitoring_time_and_slouch_streak(self):
        tracker = ErgonomicsTracker()
        tracker.step(0.4, 0)
        tracker.step(0.4, 0)
        self.assertAlmostEqual(tracker.time_erguida, 0.8)
        self.assertEqual(tracker.slouch_streak, 0.0)

        tracker.step(0.5, 1)
        tracker.step(0.5, 1)
        self.assertAlmostEqual(tracker.time_encorvada, 1.0)
        self.assertAlmostEqual(tracker.slouch_streak, 1.0)

        # Al enderezarse, slouch_streak se reinicia pero time_encorvada se conserva
        tracker.step(0.2, 0)
        self.assertEqual(tracker.slouch_streak, 0.0)
        self.assertAlmostEqual(tracker.time_encorvada, 1.0)

    def test_active_pause_advances_only_while_holding_target_pose(self):
        tracker = ErgonomicsTracker()
        tracker.start_pausa()
        self.assertTrue(tracker.pausa_activa)
        self.assertEqual(tracker.pausa_step, 0)

        # Pose incorrecta NO avanza el progreso ni suma tiempo de monitoreo
        for _ in range(10):
            tracker.step(0.5, 0)
        self.assertEqual(tracker.pausa_hold_elapsed, 0.0)
        self.assertEqual(tracker.time_erguida, 0.0)

        # Sostener clase objetivo (CUELLO_IZQ = 2) durante 2.5s
        for _ in range(5):
            tracker.step(0.5, PAUSA_SEQUENCE[0])
        self.assertAlmostEqual(tracker.pausa_hold_elapsed, 2.5)
        self.assertEqual(tracker.pausa_step, 0)

        # Si pierde la pose, el progreso queda pausado en 2.5s
        tracker.step(0.5, 1)
        tracker.step(0.5, None)
        self.assertAlmostEqual(tracker.pausa_hold_elapsed, 2.5)

        # Completa los otros 2.5s -> avanza al ejercicio 2 (CUELLO_DER = 3)
        for _ in range(5):
            tracker.step(0.5, PAUSA_SEQUENCE[0])
        self.assertTrue(tracker.pausa_completed[0])
        self.assertEqual(tracker.pausa_step, 1)
        self.assertEqual(tracker.pausa_hold_elapsed, 0.0)

        # Completar los 3 ejercicios restantes
        for step_idx in range(1, len(PAUSA_SEQUENCE)):
            ticks = int(PAUSA_DURATION_SEC / 0.5)
            for _ in range(ticks):
                tracker.step(0.5, PAUSA_SEQUENCE[step_idx])
        self.assertTrue(tracker.pausa_finished)
        self.assertEqual(tracker.pausa_completed, [True, True, True, True])


class TestStreamlitApp(unittest.TestCase):
    def test_app_renders_and_active_pause_controls(self):
        with patch.dict(os.environ, {"DISABLE_CAMERA": "1"}):
            at = AppTest.from_file(str(SRC_DIR / "app.py"), default_timeout=20).run(timeout=20)
            self.assertFalse(at.exception)
            self.assertEqual(len(at.metric), 3)
            self.assertEqual(len(at.progress), 6)

            # Iniciar pausa activa (6 barras de clase + 1 barra de progreso del ejercicio)
            at.button(key="btn_start_pausa").click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["tracker"].pausa_activa)
            self.assertEqual(len(at.progress), 7)
            self.assertEqual(at.progress[-1].value, 0)

            # Pausar y reanudar
            at.button(key="btn_toggle_pause").click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["tracker"].pausa_paused)

            # Saltar los 4 ejercicios
            for _ in range(len(PAUSA_SEQUENCE)):
                at.button(key="btn_skip_pausa").click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["tracker"].pausa_finished)
            self.assertEqual(at.progress[-1].value, 100)

            # Volver al monitoreo
            at.button(key="btn_stop_pausa").click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertFalse(at.session_state["tracker"].pausa_activa)


if __name__ == "__main__":
    unittest.main()
