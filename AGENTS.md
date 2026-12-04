# AGENTS.md

Ergonomía + Pausas Activas: PyQt6 desktop app, YOLO11n-Pose + MLP (scikit-learn) posture classifier. Master's project; code and comments are in Spanish — match that style.

## Environment

- Python venv lives at `venv/` with the executable at `venv\python.exe` (venv root, NOT `venv\Scripts\`). Use `venv\python.exe` for everything (matches `lanzar_app.bat` and `capturar_muestras.bat`).
- No lint, typecheck, or CI config. No pyproject/setup.py — plain scripts + `requirements.txt`.
- Heavy artifacts are gitignored but present locally: `yolo11n-pose.pt` (`*.pt`), `modelos/*.joblib`, `resultados/*.png|*.txt`. They exist on disk; don't assume they're missing or try to regenerate them.

## Running / testing

- App entrypoint: `venv\python.exe app_pyqt.py` (Windows) / `./lanzar_app.sh` (macOS/Linux).
- Tests (unittest, no pytest config): `venv\python.exe tests\test_app_and_logic.py` from the repo root. The test file injects `src/` into `sys.path` itself; there's no `tests/__init__.py`, so `python -m unittest tests...` is unreliable.
- Tests cover `PoseSmoother`/`ErgonomicsTracker` (pure logic, no camera) AND the legacy Streamlit app via `streamlit.testing.v1.AppTest` with `DISABLE_CAMERA=1` patched in. If Streamlit tests fail on imports, check `streamlit` is installed; they don't need a webcam.

## Architecture gotchas

- `src/` is not a package: no `__init__.py`. `app_pyqt.py` inserts `src/` into `sys.path` to import `pose_monitor` / `utils_pose`. Scripts in `src/` import each other directly and resolve data via `Path(__file__).parent.parent`, so always run them from anywhere but don't restructure into packages.
- Video capture MUST use `threading.Thread`, never `QThread`: Windows COM STA requires `cv2.VideoCapture` open/read/close on the same thread (QThread → `cap_msmf.cpp -1072873821`, invisible window). UI polls via `QTimer` 33ms. Camera backend is per-OS: `CAP_DSHOW` on Windows, fallback `CAP_ANY`; macOS `CAP_AVFOUNDATION`; Linux `CAP_V4L2`.
- Class constants live in `src/pose_monitor.py` (single source of truth): 6 classes, `PAUSA_SEQUENCE = [2, 3, 4, 5]`, `PAUSA_DURATION_SEC = 5.0`, `DEFAULT_CONF_THRESHOLD = 0.55`. Don't duplicate class lists elsewhere.
- FP16 (`model.half()`) is CUDA-only; skipped on MPS (Apple Silicon) and CPU.
- `src/app.py` (Streamlit) is legacy — do not run it for the app; it exists only because the test suite still exercises it.

## Data / training pipeline (order matters)

1. `src/captura_dataset_v2.py` → `dataset/captura_<YYYYMMDD_HHMMSS>.csv` (60 samples/class, 360 total; NO `--user` arg, single CSV per run with timestamp). Collaborators run `capturar_muestras.bat` (double-click on Windows) and send their CSV to Daniel; he drops it in `dataset/` (any `captura_*.csv` works). CSVs are gitignored — they never go through git.
2. `src/entrenar_mlp_v2.py` → combines ALL CSVs found under `dataset/` (glob `captura_*.csv`, recursive), cleans NaN/inf/invalid labels, augments, trains → `modelos/clasificador_mlp_v2.joblib` + metrics/plots in `resultados/`.
3. **No fusion script needed.** Training globes all `captura_*.csv` directly. `src/fusionar_usuarios.py` deleted. `src/limpiar_dataset.py` deleted. Legacy single-user scripts (`captura_dataset.py`, `entrenar_mlp.py`, `fusionar_dataset.py`, `limpiar_dataset.py`) deleted.

- Augmentation constraint: horizontal flip is excluded for classes 2 and 3 (cuello IZQ/DER) — mirroring would swap left/right neck tilt. Keep this if touching `entrenar_mlp_v2.py`.

## Workflow

- Collaborators capture their own dataset locally (`capturar_muestras.bat` on Windows, `python src/captura_dataset_v2.py` otherwise) and send their CSV to Daniel out-of-band (email/chat); he places it in `dataset/`, retrains with `entrenar_mlp_v2.py`, and commits `modelos/` + `resultados/`. Dataset CSVs themselves are gitignored and never go through git/PRs.
- README.md is detailed and mostly accurate (architecture, commands, model results). Prefer it over guessing; only trust it over code where code confirms it.