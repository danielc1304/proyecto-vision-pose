# Monitor de Ergonomía + Pausas Activas

Proyecto final de Visión por Computador - **Opción C: YOLO Pose + MLP**

## Descripción

Sistema de monitoreo de ergonomía en tiempo real con cámara web que detecta 6 poses corporales y guía pausas activas interactivas para prevenir fatiga cervical y lumbalgia durante jornadas prolongadas frente al computador.

## Características

- **Detección en tiempo real** (60 FPS nativos) de 6 poses:
  - `POSTURA_ERGUIDA` - Espalda recta, cabeza centrada
  - `POSTURA_ENCORVADA` - Cabeza adelantada, hombros caídos
  - `CUELLO_IZQ` - Inclinación lateral cabeza hacia hombro izquierdo
  - `CUELLO_DER` - Inclinación lateral cabeza hacia hombro derecho
  - `ESTIRAMIENTO_BRAZOS_ARRIBA` - Brazos extendidos verticalmente
  - `APERTURA_PECTORAL` - Manos detrás nuca, codos abiertos

- **Dashboard en tiempo real:**
  - Métricas acumuladas: tiempo erguido vs encorvado (MM:SS)
  - Alertas visuales: amarilla al encorvarse, roja si >10s encorvado
  - Pose actual con confianza suavizada
  - Barras de probabilidad por clase (6 clases)

- **Modo Pausa Activa Guiada** (4 ejercicios × 5 segundos):
  1. Cuello Izquierda (5s)
  2. Cuello Derecha (5s)
  3. Brazos Arriba (5s)
  4. Apertura Pectoral (5s)
  - **Progreso solo avanza mientras sostienes la pose correcta** (respuesta inmediata)
  - Barra de progreso en tiempo real
  - Feedback visual: ✅ Correcto / ❌ Corrige a [pose objetivo]

## Stack Tecnológico

- **Python 3.11** + **Streamlit 1.68** (interfaz web en tiempo real requerida por la rúbrica)
- **YOLO11n-Pose** (Ultralytics) + FP16 en GPU CUDA (fallback automático a CPU)
- **MLPClassifier** (scikit-learn) arquitectura (128, 64) + `StandardScaler`
- **Data Augmentation**: ruido gaussiano, rotación ±3°, escala ±8%, espejado selectivo (excluye cuello IZQ/DER)

## Instalación

```bash
git clone https://github.com/danielc1304/proyecto-vision-pose.git
cd proyecto-vision-pose

# Crear entorno virtual
python -m venv venv
venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

## Uso

```bash
# Ejecutar aplicación Streamlit (requerida por la rúbrica)
venv\Scripts\streamlit.exe run src\app.py

# Alternativa desktop nativa fluida (PyQt6)
venv\python.exe app_pyqt.py
```

La versión Streamlit abrirá `http://localhost:8501` con video MJPEG fluido en vivo (sin pasar frames por reruns de Streamlit), esqueleto sobre el cuerpo y panel completo. La versión PyQt6 abre una ventana nativa local con exactamente las mismas funciones.

### Controles
- **Botón "Iniciar pausa activa"**: Inicia la secuencia de 4 ejercicios (5s sostenidos c/u)
- **Progreso**: Avanza en tiempo real únicamente mientras sostienes la pose objetivo y se pausa si la pierdes
- **Botones "Pausar" / "Saltar ejercicio" / "Volver al monitoreo"**: Controlan el flujo de la rutina
- **Barra lateral ("Configuración")**: Permite cambiar índice de cámara, umbral de confianza, tiempo de alerta de encorvamiento y reiniciar métricas

## Estructura del Proyecto

```
proyecto-vision-pose/
├── app_pyqt.py                 # Aplicación desktop nativa PyQt6 (alternativa local fluida)
├── requirements.txt
├── README.md
├── src/
│   ├── app.py                  # Aplicación principal Streamlit (stream MJPEG + dashboard ligero)
│   ├── pose_monitor.py         # Lógica de suavizado, seguimiento postural, MJPG y servidor MJPEG
│   ├── utils_pose.py           # Extracción/normalización keypoints YOLO y dibujo en frame
│   ├── captura_dataset_v2.py   # Captura 6 clases (60 muestras c/u = 360 total)
│   ├── limpiar_dataset.py      # Limpieza dataset → keypoints_ergonomia.csv
│   └── entrenar_mlp_v2.py      # Entrenamiento MLP + data augmentation
├── dataset/
│   └── keypoints_ergonomia.csv # Dataset consolidado (22 features × 360 muestras)
├── modelos/
│   └── clasificador_mlp_v2.joblib # Modelo entrenado (accuracy 100%)
├── resultados/
│   ├── conf_matrix_v2.png      # Matriz de confusión
│   └── reporte_metricas_v2.txt # Métricas detalladas
└── tests/
    └── test_app_and_logic.py   # Pruebas unitarias y AppTest
```

## Dataset

- **360 muestras totales** (60 por clase × 6 clases)
- **22 features** (11 keypoints × 2 coords x,y normalizados)
- **Normalización**: centrado en punto medio hombros + escalado por distancia entre hombros (invarianza a distancia cámara)
- **Split**: 80/20 estratificado, 5-fold CV

## Resultados del Modelo

| Métrica | Valor |
|---------|-------|
| **Accuracy (test)** | **100%** (72/72) |
| **CV Accuracy (5-fold)** | 99.94% ± 0.0011 |
| **Arquitectura MLP** | (128, 64) + StandardScaler |
| **Alpha (L2)** | 1e-4 |

| Clase | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| POSTURA_ERGUIDA | 1.00 | 1.00 | 1.00 | 12 |
| POSTURA_ENCORVADA | 1.00 | 1.00 | 1.00 | 12 |
| CUELLO_IZQ | 1.00 | 1.00 | 1.00 | 12 |
| CUELLO_DER | 1.00 | 1.00 | 1.00 | 12 |
| ESTIRAMIENTO_BRAZOS_ARRIBA | 1.00 | 1.00 | 1.00 | 12 |
| APERTURA_PECTORAL | 1.00 | 1.00 | 1.00 | 12 |

**Matriz de confusión**: Diagonal perfecta (72/72 aciertos)

## Data Augmentation

| Técnica | Parámetros |
|---------|------------|
| Ruido gaussiano | σ = 0.015 |
| Rotación | ±3° |
| Escalado | ±8% |
| Espejado horizontal | 50% (excluye clases 2,3 - cuello) |

**Factor de aumento**: 6.3x (288 → 1818 muestras train)

## Arquitectura

```
VideoStreamManager (Thread)            Streamlit (@st.fragment run_every=0.15)
├── Captura OpenCV + inferencia /2     ├── Video en vivo con esqueleto real
├── YOLO11n-Pose (FP16 GPU / CPU)      ├── Dashboard KPIs (Erguida / Encorvada / Salud)
├── MLPClassifier v2 (6 clases)        ├── Alertas posturales (>10s continuos)
└── PoseSmoother (promedio móvil 4)    ├── Gráfico ECharts de probabilidades
                                       └── Pausa Activa Guiada (5s reales sostenidos)
```

## Limitaciones Conocidas

- Requiere buena iluminación frontal
- Un solo usuario en cámara (primer detection)
- Distancia óptima: 0.5-1.5m de la cámara
- No funciona bien con oclusiones severas (manos en cara, objetos)
- Modelo entrenado con 3 usuarios - generalización limitada a nuevos usuarios

## Trabajo Futuro

- [ ] Fine-tuning YOLO Pose para keypoints específicos
- [ ] Recolectar dataset multi-usuario (>20 usuarios)
- [ ] Exportar a ONNX para deployment multiplataforma
- [ ] Métricas de fatiga acumulada por día/semana
- [ ] Notificaciones de escritorio (system tray)

## Autores

- **Daniel C.** - Desarrollo completo (app, modelo, dataset, UI)

## Licencia

Proyecto académico - Maestría en Visión por Computador

---

*Última actualización: Diciembre 2026*