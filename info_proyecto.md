# Info del Proyecto - Monitor de Ergonomía + Pausas Activas

## Ruta del Proyecto
```
C:\Users\danic\proyecto-vision-pose
```

## Entorno Virtual
```
C:\Users\danic\proyecto-vision-pose\venv
```
- Python 3.11
- PyTorch 2.12.0.dev20260408+cu128 (CUDA 12.8)
- PyQt6
- Ultralytics YOLO11n-Pose
- scikit-learn, joblib, numpy, pandas, opencv-python

## Archivos Principales

### App Principal (Streamlit — alineada con la rúbrica)
- `src/app.py` - Aplicación Streamlit en tiempo real con stream MJPEG independiente (30 FPS sin reruns de video), métricas, alertas, barras de probabilidad y Pausa Activa Guiada
- `src/pose_monitor.py` - Suavizado temporal (`PoseSmoother`), lógica de poses sostenidas (`ErgonomicsTracker`), captura MJPG multihilo y servidor MJPEG (`VideoStreamManager`)
- `app_pyqt.py` - Versión desktop nativa en PyQt6 (corregida y completa: video fluido, KPIs, alertas, 6 barras de probabilidad y Pausa Activa Guiada)

### Módulos en `src/`
- `utils_pose.py` - Extracción/normalización keypoints YOLO (11 keypoints upper-body, normalización centrada/escalada por hombros y dibujo sobre coordenadas reales)
- `captura_dataset_v2.py` - Captura dataset 6 clases (60 muestras c/u = 360 total)
- `limpiar_dataset.py` - Limpieza y sincronización hacia `dataset/keypoints_ergonomia.csv`
- `entrenar_mlp_v2.py` - Entrenamiento MLP + data augmentation (ruido, rotación, escala, espejado selectivo excluyendo cuello IZQ/DER)

### Modelos
- `modelos/clasificador_mlp_v2.joblib` - Modelo MLP entrenado (Pipeline: StandardScaler + MLPClassifier(128,64), accuracy 100% en test)
- `modelos/clasificador_mlp.joblib` - Versión anterior (5 clases)

### Dataset
- `dataset/keypoints_ergonomia.csv` - Dataset consolidado limpio (360 muestras, 22 features, 6 clases, sincronizado desde `captura_int1_v2.csv`)

### Documentación y Pruebas
- `README.md` - Documentación completa e instrucciones de ejecución
- `tests/test_app_and_logic.py` - Pruebas unitarias y `AppTest` de Streamlit

## Clases (6)
| ID | Clase | Descripción |
|----|-------|-------------|
| 0 | POSTURA_ERGUIDA | Espalda recta, cabeza centrada |
| 1 | POSTURA_ENCORVADA | Cabeza adelantada, hombros caídos |
| 2 | CUELLO_IZQ | Inclinación lateral cabeza → hombro izq |
| 3 | CUELLO_DER | Inclinación lateral cabeza → hombro der |
| 4 | ESTIRAMIENTO_BRAZOS_ARRIBA | Brazos verticales arriba |
| 5 | APERTURA_PECTORAL | Manos detrás nuca, codos abiertos |

## Normalización Keypoints
- 11 keypoints COCO upper-body: nariz(0), orejas(3,4), hombros(5,6), codos(7,8), muñecas(9,10), caderas(11,12)
- Centrado en punto medio hombros
- Escalado por distancia entre hombros (invarianza a distancia cámara)
- Output: vector 22 features (11 × 2 coords x,y)

## Modelo MLP
- Pipeline: StandardScaler + MLPClassifier(hidden_layer_sizes=(128,64), alpha=1e-4, max_iter=800)
- Data Augmentation: ruido gaussiano (σ=0.015), rotación ±3°, escala ±8%, espejado selectivo (excluye clases 2,3 cuello)
- Accuracy: 100% en test (72/72), CV 99.94%

## Estado Actual de las Apps (`src/app.py` y `app_pyqt.py`)
**Ambas versiones funcionales y verificadas:**
- **Streamlit (`src/app.py`)**: cumple con la rúbrica y transmite el video por stream MJPEG HTTP local (`127.0.0.1`) directamente al navegador para evitar la latencia de `st.image`, mientras `@st.fragment(run_every=0.25)` actualiza métricas, alertas y Pausa Activa.
- **Desktop Nativo (`app_pyqt.py`)**: corregido el bug de layout duplicado (pantalla gris) y la referencia de memoria `QImage`; incluye dashboard completo y Pausa Activa Guiada a ~30 FPS nativos.

**Qué funciona en ambas:**
- Carga de `modelos/clasificador_mlp_v2.joblib` + `yolo11n-pose.pt` (FP16 en GPU CUDA cuando está disponible)
- Captura MJPG multihilo estable sin parpadeos y dibujo del esqueleto sobre el cuerpo real en el frame
- Suavizado temporal por promedio móvil de probabilidades (ventana de 4 inferencias)
- Métricas acumuladas (erguida, encorvada, % salud), alerta roja tras >10s continuos encorvado y 6 barras de probabilidad
- Pausa Activa Guiada (4 ejercicios × 5s reales sostenidos): el progreso avanza únicamente mientras se sostiene la pose objetivo y se pausa si la pose cambia o se pierde

## Comandos Útiles
```bash
cd C:\Users\danic\proyecto-vision-pose
# App Web Streamlit (rúbrica)
venv\Scripts\streamlit.exe run src\app.py

# App Desktop Nativa PyQt6
venv\python.exe app_pyqt.py

# Pruebas unitarias y AppTest
venv\python.exe -m unittest discover -s tests -v

# Captura dataset
venv\python.exe src\captura_dataset_v2.py

# Limpiar dataset
venv\python.exe src\limpiar_dataset.py

# Entrenar modelo
venv\python.exe src\entrenar_mlp_v2.py
```

## GPU
- RTX 5070 Laptop GPU (CUDA 12.8, sm_120)
- PyTorch 2.12 dev + cu128
- YOLO11n-Pose FP16 en GPU