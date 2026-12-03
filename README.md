# Monitor de Ergonomía + Pausas Activas

Aplicación de escritorio nativa (**PyQt6**) para monitorizar postura en tiempo real vía webcam y guiar pausas activas con ejercicios de estiramiento. Proyecto final de **Visión por Computador (Maestría)** — Opción C: YOLO Pose + MLP.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.12_CUDA_12.8-red) ![PyQt6](https://img.shields.io/badge/PyQt6-6.6-green) ![YOLO11](https://img.shields.io/badge/YOLO11n--Pose-Ultralytics-orange) ![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP-yellow)

---

## 🎯 Funcionalidades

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

## 🏗️ Arquitectura (Clave para Windows)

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

---

## 🧠 Modelo (MLP + YOLO11-Pose)

| Componente | Detalle |
|------------|---------|
| **Detector poses** | YOLO11n-Pose (Ultralytics) · FP16 en GPU · 30 FPS |
| **Features** | 11 keypoints upper-body → centrado hombros + escalado distancia hombros → **vector 22D** |
| **Clasificador** | MLP `hidden_layer_sizes=(128,64)` + `StandardScaler` (scikit-learn Pipeline) |
| **Clases** | 6 (cuello split IZQ/DER para UX pausa activa) |
| **Dataset** | 360 muestras (60/clase · 1 usuario) |
| **Augmentation** | Ruido σ=0.015 · Rotación ±3° · Escala ±8% · **Sin espejado en clases 2,3 (cuello)** |
| **Resultados** | **100% accuracy** (72/72 test) · CV 99.94% · Recall cuello IZQ/DER = 1.00 |

---

## 🚀 Instalación y Ejecución

### Requisitos
- Windows 10/11 · Python 3.11 · Webcam
- GPU NVIDIA (recomendado RTX 30/40/50) + drivers CUDA 12.x

### Pasos
```bash
git clone https://github.com/danielc1304/proyecto-vision-pose.git
cd proyecto-vision-pose

# Crear entorno e instalar dependencias
python -m venv venv
venv\Scripts\pip install -r requirements.txt

# Para RTX 5070 (sm_120 Blackwell) - PyTorch nightly CUDA 12.8
venv\Scripts\pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

### Ejecutar
| Plataforma | Comando |
|------------|---------|
| **Windows** | Doble clic en `lanzar_app.bat` |
| **Linux / macOS / WSL** | `./lanzar_app.sh` |

Los launchers usan la ruta absoluta al `python.exe` del venv → funcionan en cualquier PC sin activar entorno manualmente.

---

## 📁 Estructura del Proyecto

```
proyecto-vision-pose/
├── app_pyqt.py                 # UI principal (MainWindow, QTimer, ModelLoaderThread)
├── lanzar_app.bat / .sh        # Launchers multiplataforma
├── requirements.txt            # Dependencias pip
├── info_proyecto.md            # Handoff técnico para siguiente agente
├── yolo11n-pose.pt             # Modelo YOLO11n-Pose (6.2 MB)
├── modelos/
│   └── clasificador_mlp_v2.joblib   # MLP entrenado (Pipeline sklearn)
├── dataset/
│   └── keypoints_ergonomia.csv    # 360 muestras × 23 columnas
├── src/
│   ├── pose_monitor.py           # LÓGICA CENTRAL (VideoStreamManager, ErgonomicsTracker, PoseSmoother)
│   ├── utils_pose.py             # Extracción/normalización keypoints YOLO
│   ├── captura_dataset_v2.py     # Captura interactiva 6 clases
│   ├── entrenar_mlp_v2.py        # Entrenamiento + augmentation selectivo
│   ├── limpiar_dataset.py        # Limpieza CSV
│   └── app.py                    # Legacy Streamlit (no usar)
└── tests/
    └── test_app_and_logic.py     # Tests unitarios básicos
```

---

## 🔬 Pipeline de Datos (Frame a Frame)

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

## ⚙️ Decisiones de Arquitectura Críticas

| Decisión | Por qué |
|----------|---------|
| **PyQt6 > Streamlit** | Streamlit + OpenCV = flickering DOM, ~10 FPS, `StreamlitInvalidLayoutContextError`. PyQt6 = 60 FPS nativo. |
| **MLP > Heurísticas** | Rúbrica exige matriz confusión, métricas por clase, accuracy. MLP entrena en segundos. |
| **6 clases (split cuello)** | UX: ejercicios cuello IZQ/DER distintos. Requiere no-mirror augmentation. |
| **threading.Thread (no QThread)** | Evita problemas COM STA Windows con DirectShow/MSMF. |
| **Inferencia cada 2 frames** | Balance: ~15 FPS inferencia, 30 FPS display. |
| **FP16 (model.half())** | RTX 5070 requiere PyTorch nightly cu128. 2× velocidad. |
| **PoseSmoother ventana 4** | Elimina jitter sin lag perceptible. |
| **ErgonomicsTracker (dataclass)** | Estado inmutable via snapshots (lock-free reads UI). FSA pausa activa limpia. |

---

## 📊 Resultados del Modelo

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

## 📈 Data Augmentation

| Técnica | Parámetros |
|---------|------------|
| Ruido gaussiano | σ = 0.015 |
| Rotación | ±3° |
| Escalado | ±8% |
| Espejado horizontal | 50% (excluye clases 2,3 - cuello) |

**Factor de aumento:** 6.3x (288 → 1818 muestras train)

---

## 🛠️ Scripts de Desarrollo

```bash
# Capturar nuevo dataset (60 muestras/clase)
venv\Scripts\python.exe src\captura_dataset_v2.py

# Limpiar dataset (quita NaN, balancea)
venv\Scripts\python.exe src\limpiar_dataset.py

# Entrenar modelo (con augmentation selectivo)
venv\Scripts\python.exe src\entrenar_mlp_v2.py

# Test rápido utils_pose (webcam + esqueleto)
venv\Scripts\python.exe src\utils_pose.py
```

---

## 📚 Documentación Adicional

- **`info_proyecto.md`** — Handoff técnico completo para siguiente agente
- **`RESUMEN_TECNICO_PROYECTO.md`** — En `Documents/Maestría/Machine Learning/Proyecto Final/` — Arquitectura, pipeline, decisiones, lessons learned

---

## 👥 Créditos

**Integrante 1 (GPU/Entrenamiento/Host):** Daniel — Arquitectura PyQt6, entrenamiento MLP, dataset, deployment
**Stack:** YOLO11-Pose (Ultralytics) · scikit-learn · PyQt6 · OpenCV · PyTorch CUDA 12.8

---

## 📄 Licencia

Proyecto académico — Maestría en Visión por Computador / Producción de VFX con IA.