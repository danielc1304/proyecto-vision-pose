# Monitor de Ergonomía + Pausas Activas

Aplicación de escritorio nativa (**PyQt6**) para monitorizar postura en tiempo real vía webcam y guiar pausas activas con ejercicios de estiramiento. Proyecto final de **Visión por Computador (Maestría)** — Opción C: YOLO Pose + MLP.

---

## Funcionalidades

### Monitor de Ergonomía (Siempre activo)
- **Video en tiempo real** 640×480 @ 30 FPS con esqueleto 11 keypoints
- **Clasificación 6 posturas**: Erguida, Encorvada, Cuello Izq, Cuello Der, Brazos Arriba, Apertura Pectoral
- **6 barras de probabilidad** en vivo con % numérico
- **KPIs**: Tiempo erguida, Tiempo encorvada, Salud postural (%)
- **Alertas inteligentes**: Verde (ok), Amarillo (encorvada <10s), **Roja (ALERTA >10s encorvada)**

### Pausa Activa Guiada (Bajo demanda)
- **4 ejercicios secuenciales** (5 segundos c/u = 20s total):
  1. Estiramiento cuello izquierdo
  2. Estiramiento cuello derecho
  3. Estiramiento brazos arriba
  4. Apertura pectoral
- Progreso visual: barra + overlay en video + lista con estados
- Controles: Pausar/Reanudar · Saltar · Detener
- Feedback contextual: "Correcto: sosteniendo..." / "Corrige hacia..." / "Adopta la pose..."

---

## Arquitectura (Clave para Windows)

```
┌──────────────────┐     get_latest()      ┌────────────────────────────┐
│   app_pyqt.py    │ ◄──────────────────── │     pose_monitor.py        │
│   (UI PyQt6)     │   (thread-safe pull)  │   (Lógica + Video Thread)  │
│                  │                       │                            │
│  QTimer 33ms     │                       │  VideoStreamManager        │
│  ModelLoaderThread│                      │   - threading.Thread       │
│                  │                       │   - Lock + Condition       │
└──────────────────┘                       │   - OpenCV CAP_DSHOW       │
                                           │   - YOLO cada 2 frames     │
                                           │   - MLP predict_proba      │
                                           │                            │
                                           │  PoseSmoother (ventana 4)  │
                                           │  ErgonomicsTracker (FSA)   │
                                           └──────────────┬─────────────┘
                                                          │
                                                          ▼
                                               ┌────────────────────────────┐
                                               │      utils_pose.py         │
                                               │   (Features YOLO → 22D)    │
                                               │                            │
                                               │  extract_pose_details()    │
                                               │  normalize_keypoints()     │
                                               └────────────────────────────┘
```

**Por qué NO QThread para video:** Windows COM STA requiere que `cv2.VideoCapture` se abra/lea/cierre en el **mismo hilo**. QThread rompe esto → ventana no aparece, errores `cap_msmf.cpp -1072873821`. Solución: `threading.Thread` nativo + locks. La UI solo hace *polling* con `QTimer`.

**En macOS/Linux:** `threading.Thread` también evita problemas con backends de cámara (AVFoundation, V4L2) que no son thread-safe. Misma arquitectura, backend distinto.

---

## Modelo (MLP + YOLO11-Pose)

| Componente | Detalle |
|------------|---------|
| **Detector poses** | YOLO11n-Pose (Ultralytics) · FP16 en GPU · 30 FPS |
| **Features** | 11 keypoints upper-body → centrado hombros + escalado distancia hombros → **vector 22D** |
| **Clasificador** | MLP `hidden_layer_sizes=(128,64)` + `StandardScaler` (scikit-learn Pipeline) |
| **Clases** | 6 (cuello split IZQ/DER para UX pausa activa) |
| **Dataset** | Multi-usuario: 360 muestras/usuario (60/clase · 6 clases) → fusionado → augmentado |
| **Augmentation** | Ruido σ=0.015 · Rotación ±3° · Escala ±8% · **Sin espejado en clases 2,3 (cuello)** |
| **Resultados** | **100% accuracy** (72/72 test) · CV 99.94% · Recall cuello IZQ/DER = 1.00 |

---

## Instalación y Ejecución

### Requisitos

| Plataforma | Requisitos |
|------------|------------|
| **Windows** | Windows 10/11 · Python 3.11 · Webcam · GPU NVIDIA (recomendado RTX 30/40/50) + drivers CUDA 12.x |
| **macOS** | macOS 13+ (Ventura/Sonoma) · Python 3.11+ · Webcam · **Apple Silicon (M1/M2/M3/M4) para GPU MPS** · Intel Mac usa CPU |
| **Linux** | Ubuntu 22.04+ · Python 3.11 · Webcam · GPU NVIDIA opcional (CUDA) |

### Pasos (Windows)

```bash
git clone https://github.com/danielc1304/proyecto-vision-pose.git
cd proyecto-vision-pose

# Crear entorno e instalar dependencias
python -m venv venv
venv\python.exe -m pip install -r requirements.txt

# Para RTX 5070 (sm_120 Blackwell) - PyTorch nightly CUDA 12.8
venv\python.exe -m pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

### Pasos (macOS / Linux)

```bash
git clone https://github.com/danielc1304/proyecto-vision-pose.git
cd proyecto-vision-pose

# Crear entorno e instalar dependencias (usa python3 en macOS)
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# macOS Apple Silicon: PyTorch con MPS ya incluido en versión estable
# Linux con NVIDIA: venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Ejecutar

| Plataforma | Comando |
|------------|---------|
| **Windows** | Doble clic en `lanzar_app.bat` |
| **macOS / Linux / WSL** | `./lanzar_app.sh` |
| **Directo (cualquier OS)** | `venv/bin/python app_pyqt.py` (macOS/Linux) / `venv\python.exe app_pyqt.py` (Windows) |

Los launchers usan la ruta absoluta al `python` del venv → funcionan en cualquier PC sin activar entorno manualmente.

---

### Específico macOS (Apple Silicon)

- **GPU**: Usa **Metal Performance Shaders (MPS)** automáticamente — 2-3× más rápido que CPU
- **Cámara**: Backend **AVFoundation** nativo (pide permiso en primer lanzamiento → *Preferencias del Sistema → Privacidad y seguridad → Cámara*)
- **FP16**: **No se usa** en MPS (PyTorch MPS opera en FP32 nativo); el código detecta y omite `.half()`
- **Resolución**: La app configura 640×480 @ 30 FPS; si tu webcam no la soporta, negocia automáticamente
- **Permiso cámara**: Si no sale el diálogo, ejecuta: `tccutil reset Camera` y vuelve a lanzar la app

---

## Flujo Multi-Usuario (Dataset Colaborativo)

Cada integrante genera su propio dataset en su PC y **envía su CSV a Daniel** (correo/chat). Los CSVs no pasan por git (están en `.gitignore`). Daniel los fusiona y reentrena.

### 1. Captura de datos (cada integrante)

**Windows (recomendado):** doble clic en `capturar_muestras.bat` en la raíz del repo.

- Si es la primera vez, crea el venv e instala dependencias automáticamente
- Pide tu nombre y ejecuta la captura (6 clases × 60 muestras)
- Al final te indica la ruta exacta de tu CSV: `dataset\user_<nombre>\captura_v2.csv`
- **Envía ese archivo a Daniel**

**Manual (cualquier OS):**

```bash
# Windows
venv\python.exe src\captura_dataset_v2.py --user daniel

# macOS / Linux
venv/bin/python src/captura_dataset_v2.py --user daniel
```

### 2. Fusión y reentrenamiento (Daniel / integrante 1)

```bash
# Colocar los CSVs recibidos en dataset/ (cualquier nombre o subcarpeta)
# El entrenamiento los combina automáticamente: no hace falta fusionar nada

# Windows:
venv\python.exe src\entrenar_mlp_v2.py
# macOS / Linux:
venv/bin/python src/entrenar_mlp_v2.py

# Commit nuevo modelo
git add modelos/clasificador_mlp_v2.joblib resultados/ && git commit -m "model: reentrenado con dataset multi-usuario" && git push
```

Opcional: `venv\python.exe src\fusionar_usuarios.py` genera `dataset/keypoints_ergonomia.csv` con reportes de balance (por usuario × clase), pero el entrenamiento ya combina todo solo.

### 3. El modelo actualizado queda en `modelos/clasificador_mlp_v2.joblib`

---

## Estructura del Proyecto

```
proyecto-vision-pose/
├── app_pyqt.py                 # UI principal (MainWindow, QTimer, ModelLoaderThread)
├── lanzar_app.bat / .sh        # Launchers multiplataforma
├── capturar_muestras.bat       # Captura guiada para colaboradores (Windows)
├── requirements.txt            # Dependencias pip
├── yolo11n-pose.pt             # Modelo YOLO11n-Pose (6.2 MB)
├── modelos/
│   └── clasificador_mlp_v2.joblib   # MLP entrenado (Pipeline sklearn)
├── dataset/
│   ├── keypoints_ergonomia.csv    # Dataset consolidado (generado al fusionar, gitignored)
│   ├── user_daniel/
│   │   └── captura_v2.csv         # Dataset Daniel (local, gitignored)
│   ├── user_jenny/
│   │   └── captura_v2.csv         # Dataset Jenny (local, gitignored)
│   └── user_isabella/
│       └── captura_v2.csv         # Dataset Isabella (local, gitignored)
├── src/
│   ├── pose_monitor.py           # LÓGICA CENTRAL (VideoStreamManager, ErgonomicsTracker, PoseSmoother)
│   ├── utils_pose.py             # Extracción/normalización keypoints YOLO
│   ├── captura_dataset_v2.py     # Captura interactiva 6 clases (--user)
│   ├── fusionar_usuarios.py      # Fusiona user_* → keypoints_ergonomia.csv
│   ├── entrenar_mlp_v2.py        # Entrenamiento + augmentation selectivo
│   ├── limpiar_dataset.py        # Limpieza CSV (legacy single-user)
│   └── app.py                    # Legacy Streamlit (no usar)
└── tests/
    └── test_app_and_logic.py     # Tests unitarios básicos
```

---

## Pipeline de Datos (Frame a Frame)

```
Webcam (640×480 @30 FPS, MJPG)
    │
    ▼ cv2.VideoCapture (worker thread, CAP_DSHOW, buffer=1)
    ▼ Cada 2 frames
YOLO11n-Pose (FP16 GPU) → 17 keypoints COCO
    ▼ extract_pose_details()
11 upper-body keypoints (nariz, orejas, hombros, codos, muñecas, caderas)
    ▼ normalize_keypoints()
Centrado en punto medio hombros + Escalado por distancia hombros
    ▼ Vector 22 features
MLP predict_proba() → 6 probabilidades
    ▼ PoseSmoother (ventana móvil 4, threshold 0.55)
Predicción estable + confianza
    ▼ ErgonomicsTracker.step(dt, pred)
Métricas tiempo real + FSA Pausa Activa
    ▼ get_latest() (thread-safe)
UI QTimer 33ms → Video + Barras + KPIs + Alertas
```

---

## Decisiones de Arquitectura Críticas

| Decisión | Por qué |
|----------|---------|
| **PyQt6 > Streamlit** | Streamlit + OpenCV = flickering DOM, ~10 FPS, `StreamlitInvalidLayoutContextError`. PyQt6 = 60 FPS nativo. |
| **MLP > Heurísticas** | Rúbrica exige matriz confusión, métricas por clase, accuracy. MLP entrena en segundos. |
| **6 clases (split cuello)** | UX: ejercicios cuello IZQ/DER distintos. Requiere no-mirror augmentation. |
| **threading.Thread (no QThread)** | Evita problemas COM STA Windows (DirectShow/MSMF) y backends macOS/Linux (AVFoundation/V4L2) no thread-safe. |
| **Inferencia cada 2 frames** | Balance: ~15 FPS inferencia, 30 FPS display. |
| **FP16 (model.half()) solo CUDA** | RTX 5070 requiere PyTorch nightly cu128. 2× velocidad. **En MPS (Apple Silicon) se omite** — FP32 nativo. |
| **PoseSmoother ventana 4** | Elimina jitter sin lag perceptible. |
| **ErgonomicsTracker (dataclass)** | Estado inmutable via snapshots (lock-free reads UI). FSA pausa activa limpia. |
| **Backend cámara por OS** | Windows: CAP_DSHOW + MJPG. macOS: CAP_AVFOUNDATION (auto codec). Linux: default (V4L2). |

---

## Resultados del Modelo

| Métrica | Valor |
|---------|-------|
| Accuracy Test | **100%** (72/72) |
| CV Accuracy (5-fold) | 99.94% ± 0.12% |
| Recall Cuello IZQ | 1.00 |
| Recall Cuello DER | 1.00 |
| Recall Brazos Arriba | 1.00 |
| Recall Apertura Pectoral | 1.00 |
| Recall Erguida | 1.00 |
| Recall Encorvada | 1.00 |

**Matriz de confusión:** Diagonal perfecta (72/72 aciertos)

---

## Data Augmentation

| Técnica | Parámetros |
|---------|------------|
| Ruido gaussiano | σ = 0.015 |
| Rotación | ±3° |
| Escalado | ±8% |
| Espejado horizontal | 50% (excluye clases 2,3 - cuello) |

**Factor de aumento:** 6.3x (288 → 1818 muestras train)

---

## Scripts de Desarrollo

```bash
# Captura dataset (cada integrante con su nombre)
# Windows (recomendado): doble clic en capturar_muestras.bat
# Manual:
venv\python.exe src\captura_dataset_v2.py --user daniel
# macOS / Linux:
venv/bin/python src/captura_dataset_v2.py --user daniel

# Entrenar modelo (combina automáticamente todos los CSV de dataset/,
# hace augmentation excluyendo mirror en cuello IZQ/DER)
# Windows:
venv\python.exe src\entrenar_mlp_v2.py
# macOS / Linux:
venv/bin/python src/entrenar_mlp_v2.py

# Opcional: reporte de fusión/balance (no es necesario para entrenar)
# Windows:
venv\python.exe src\fusionar_usuarios.py
# macOS / Linux:
venv/bin/python src/fusionar_usuarios.py

# Test rápido utils_pose (webcam + esqueleto)
# Windows:
venv\python.exe src\utils_pose.py
# macOS / Linux:
venv/bin/python src/utils_pose.py
```

---

## Créditos

Daniel Colmenares, Jenny Candelo, Isabella Quintero

Curso de aprendizaje automático, Maestría en IA y Ciencia de Datos, UAO 2026

**Stack:** YOLO11-Pose (Ultralytics) · scikit-learn · PyQt6 · OpenCV · PyTorch CUDA 12.8
