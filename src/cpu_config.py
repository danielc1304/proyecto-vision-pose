"""
Configuración para compatibilidad CPU / gráficas integradas / hardware antiguo.

Este módulo centraliza toda la configuración relacionada con rendimiento
y compatibilidad en hardware limitado (CPU only, iGPU Intel/AMD, laptops antiguas).

Uso:
    from cpu_config import CPUConfig
    
    # O usar variables de entorno:
    # export YOLO_INPUT_RES=320x240
    # export YOLO_FRAME_SKIP=3
    # export YOLO_JPEG_QUALITY=60
    # export YOLO_USE_ONNX=1
    # export YOLO_ONNX_PROVIDER=CPUExecutionProvider
"""

import os
import platform
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path


@dataclass
class CPUConfig:
    """Configuración unificada para modo CPU / hardware limitado."""
    
    # === RESOLUCIÓN DE ENTRADA ===
    # Opciones recomendadas: (320, 240), (480, 360), (640, 480)
    # 320x240 = más rápido, menos preciso para poses lejanas
    # 480x360 = balance recomendado para CPU
    # 640x480 = calidad original (requiere GPU o CPU potente)
    input_resolution: Tuple[int, int] = (480, 360)
    
    # === FRAME SKIP ===
    # Cada N frames hacer inferencia YOLO
    # 2 = cada 2 frames (original, ~15 FPS inferencia)
    # 3 = cada 3 frames (~10 FPS inferencia, recomendado CPU)
    # 4 = cada 4 frames (~7.5 FPS inferencia, CPU muy lento)
    frame_skip: int = 3
    
    # === MODELO YOLO ===
    # 'yolo11n-pose' = nano (original, 6.2 MB, 2.6M params)
    # 'yolo11s-pose' = small (más preciso, más lento)
    # Para CPU muy limitado, quedarse con 'yolo11n-pose'
    model_name: str = "yolo11n-pose.pt"
    
    # === ONNX / ONNX RUNTIME ===
    # Si True, exporta/usa ONNX para inferencia CPU más rápida
    use_onnx: bool = False
    onnx_model_path: Optional[str] = None  # Auto-generado si None
    onnx_providers: List[str] = field(default_factory=lambda: [
        "CPUExecutionProvider"
    ])
    # Si True, usa ONNX Runtime para inferencia (más rápido en CPU que PyTorch)
    use_onnxruntime: bool = False
    
    # === QUANTIZATION (INT8) ===
    # Requiere ONNX + onnxruntime + onnxruntime-quantization
    # Reduce tamaño modelo ~4x y acelera 2-3x en CPU con AVX2/AVX-512
    use_int8: bool = False
    int8_model_path: Optional[str] = None
    
    # === TORCH COMPILE (PyTorch 2.0+) ===
    # Acelera modelo PyTorch en CPU con fusion de kernels
    # Solo disponible en PyTorch 2.0+
    use_torch_compile: bool = False
    torch_compile_mode: str = "reduce-overhead"  # "default", "reduce-overhead", "max-autotune"
    
    # === JPEG QUALITY (streaming MJPEG) ===
    # 80 = original, 60 = más rápido streaming, 40 = mínimo aceptable
    jpeg_quality: int = 60
    
    # === CONFIDENCE THRESHOLD ===
    # Umbral para detectar hombros válidos
    # En CPU con resolución baja, puede necesitar bajar a 0.4-0.45
    conf_threshold: float = 0.5
    
    # === POSE SMOOTHER ===
    # Ventana de suavizado (frames)
    # En CPU con frame_skip alto, reducir ventana a 2-3
    smoother_window: int = 3
    smoother_max_missed: int = 2
    
    # === THREADING ===
    # Hilos para ONNX Runtime / OpenMP / PyTorch
    # 0 = auto (todos los cores)
    num_threads: int = 0
    
    # === CAMERA SETTINGS ===
    camera_fps: int = 30
    camera_buffer_size: int = 1
    # MJPG solo en Windows; en Linux/macOS puede causar problemas en CPU lento
    force_mjpg_windows: bool = True
    
    # === RENDERING ===
    # Dibujar esqueleto en frame (puede desactivarse para máximo FPS)
    draw_skeleton: bool = True
    draw_keypoints: bool = True
    skeleton_thickness: int = 1  # 1 = más rápido que 2
    
    # === MJPEG STREAMING ===
    # Calidad JPEG para servidor MJPEG (si se usa)
    mjpeg_jpeg_quality: int = 60
    
    def __post_init__(self):
        """Validaciones y ajustes automáticos."""
        # Ajustar frame_skip mínimo
        if self.frame_skip < 1:
            self.frame_skip = 1
        if self.frame_skip > 5:
            self.frame_skip = 5
            
        # Validar resolución
        w, h = self.input_resolution
        if w < 160 or h < 120:
            self.input_resolution = (320, 240)
        if w > 1280 or h > 720:
            self.input_resolution = (640, 480)
            
        # Ajustar smoother_window según frame_skip
        if self.smoother_window > self.frame_skip * 2:
            self.smoother_window = max(2, self.frame_skip)
            
        # Validar JPEG quality
        self.jpeg_quality = max(30, min(95, self.jpeg_quality))
        self.mjpeg_jpeg_quality = max(30, min(95, self.mjpeg_jpeg_quality))
        
        # Validar conf_threshold
        self.conf_threshold = max(0.2, min(0.8, self.conf_threshold))


# Instancia global de configuración (se puede sobrescribir con env vars)
_config_instance: Optional[CPUConfig] = None


def get_cpu_config() -> CPUConfig:
    """Obtiene la configuración global, creándola si no existe."""
    global _config_instance
    if _config_instance is None:
        _config_instance = CPUConfig.from_env()
    return _config_instance


def set_cpu_config(config: CPUConfig) -> None:
    """Establece la configuración global."""
    global _config_instance
    _config_instance = config


def apply_env_overrides(config: CPUConfig) -> CPUConfig:
    """Aplica sobrescrituras desde variables de entorno."""
    
    # Resolución: YOLO_INPUT_RES=320x240
    if "YOLO_INPUT_RES" in os.environ:
        try:
            w, h = map(int, os.environ["YOLO_INPUT_RES"].split("x"))
            config.input_resolution = (w, h)
        except:
            pass
    
    # Frame skip: YOLO_FRAME_SKIP=3
    if "YOLO_FRAME_SKIP" in os.environ:
        try:
            config.frame_skip = int(os.environ["YOLO_FRAME_SKIP"])
        except:
            pass
    
    # Modelo: YOLO_MODEL=yolo11n-pose.pt
    if "YOLO_MODEL" in os.environ:
        config.model_name = os.environ["YOLO_MODEL"]
    
    # ONNX: YOLO_USE_ONNX=1
    if "YOLO_USE_ONNX" in os.environ:
        config.use_onnx = os.environ["YOLO_USE_ONNX"].lower() in ("1", "true", "yes")
    
    # ONNX Runtime: YOLO_USE_ONNXRUNTIME=1
    if "YOLO_USE_ONNXRUNTIME" in os.environ:
        config.use_onnxruntime = os.environ["YOLO_USE_ONNXRUNTIME"].lower() in ("1", "true", "yes")
    
    # INT8: YOLO_USE_INT8=1
    if "YOLO_USE_INT8" in os.environ:
        config.use_int8 = os.environ["YOLO_USE_INT8"].lower() in ("1", "true", "yes")
    
    # Torch compile: YOLO_TORCH_COMPILE=1
    if "YOLO_TORCH_COMPILE" in os.environ:
        config.use_torch_compile = os.environ["YOLO_TORCH_COMPILE"].lower() in ("1", "true", "yes")
    
    # JPEG quality: YOLO_JPEG_QUALITY=60
    if "YOLO_JPEG_QUALITY" in os.environ:
        try:
            config.jpeg_quality = int(os.environ["YOLO_JPEG_QUALITY"])
        except:
            pass
    
    # Conf threshold: YOLO_CONF_THRESHOLD=0.45
    if "YOLO_CONF_THRESHOLD" in os.environ:
        try:
            config.conf_threshold = float(os.environ["YOLO_CONF_THRESHOLD"])
        except:
            pass
    
    # Frame skip: YOLO_FRAME_SKIP=3
    if "YOLO_FRAME_SKIP" in os.environ:
        try:
            config.frame_skip = int(os.environ["YOLO_FRAME_SKIP"])
        except:
            pass
    
    # Torch compile mode: YOLO_TORCH_COMPILE_MODE=reduce-overhead
    if "YOLO_TORCH_COMPILE_MODE" in os.environ:
        config.torch_compile_mode = os.environ["YOLO_TORCH_COMPILE_MODE"]
    
    # Threads: YOLO_NUM_THREADS=4
    if "YOLO_NUM_THREADS" in os.environ:
        try:
            config.num_threads = int(os.environ["YOLO_NUM_THREADS"])
        except:
            pass
    
    # ONNX providers: YOLO_ONNX_PROVIDERS=CPUExecutionProvider,OpenVINOExecutionProvider
    if "YOLO_ONNX_PROVIDERS" in os.environ:
        config.onnx_providers = [p.strip() for p in os.environ["YOLO_ONNX_PROVIDERS"].split(",")]
    
    # Draw skeleton: YOLO_DRAW_SKELETON=0
    if "YOLO_DRAW_SKELETON" in os.environ:
        config.draw_skeleton = os.environ["YOLO_DRAW_SKELETON"].lower() in ("1", "true", "yes")
    
    # Force MJPG Windows: YOLO_FORCE_MJPG=0
    if "YOLO_FORCE_MJPG" in os.environ:
        config.force_mjpg_windows = os.environ["YOLO_FORCE_MJPG"].lower() in ("1", "true", "yes")
    
    return config


# Añadir método de clase para crear desde env
CPUConfig.from_env = classmethod(lambda cls: apply_env_overrides(cls()))


# === PRESETS RECOMENDADOS ===

def get_preset_ultrafast() -> CPUConfig:
    """Máxima velocidad para CPU muy antiguo / iGPU antigua."""
    return CPUConfig(
        input_resolution=(320, 240),
        frame_skip=4,
        model_name="yolo11n-pose.pt",
        use_onnx=True,
        use_onnxruntime=True,
        jpeg_quality=50,
        conf_threshold=0.4,
        smoother_window=2,
        mjpeg_jpeg_quality=50,
        draw_skeleton=True,
        skeleton_thickness=1,
        num_threads=0,
    )


def get_preset_balanced() -> CPUConfig:
    """Balance velocidad/calidad para CPU moderno / iGPU Intel UHD / AMD Vega."""
    return CPUConfig(
        input_resolution=(480, 360),
        frame_skip=3,
        model_name="yolo11n-pose.pt",
        use_onnx=True,
        use_onnxruntime=True,
        jpeg_quality=60,
        conf_threshold=0.45,
        smoother_window=3,
        mjpeg_jpeg_quality=60,
        draw_skeleton=True,
        skeleton_thickness=1,
        num_threads=0,
    )


def get_preset_quality() -> CPUConfig:
    """Calidad prioritaria para CPU potente / iGPU moderna (Intel Iris Xe, AMD RDNA2)."""
    return CPUConfig(
        input_resolution=(640, 480),
        frame_skip=2,
        model_name="yolo11n-pose.pt",
        use_onnx=True,
        use_onnxruntime=True,
        jpeg_quality=70,
        conf_threshold=0.5,
        smoother_window=4,
        mjpeg_jpeg_quality=70,
        draw_skeleton=True,
        skeleton_thickness=1,
        num_threads=0,
    )


def get_preset_auto() -> CPUConfig:
    """Detecta hardware y selecciona preset automáticamente."""
    import psutil
    
    # Detectar CPU
    cpu_count = psutil.cpu_count(logical=True) or 4
    cpu_freq = psutil.cpu_freq()
    max_freq = cpu_freq.max if cpu_freq else 2000
    
    # Heurística simple
    if cpu_count <= 4 and max_freq < 2500:
        return get_preset_ultrafast()
    elif cpu_count <= 8 and max_freq < 3500:
        return get_preset_balanced()
    else:
        return get_preset_quality()


# Añadir método de clase
CPUConfig.get_preset_ultrafast = staticmethod(get_preset_ultrafast)
CPUConfig.get_preset_balanced = staticmethod(get_preset_balanced)
CPUConfig.get_preset_quality = staticmethod(get_preset_quality)
CPUConfig.get_preset_auto = staticmethod(get_preset_auto)


# === FUNCIONES DE UTILIDAD ===

def get_optimal_onnx_providers() -> List[str]:
    """Retorna los providers ONNX óptimos según hardware disponible."""
    providers = ["CPUExecutionProvider"]
    
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        
        # Prioridad: CUDA > OpenVINO > TensorRT > CoreML > CPU
        priority = [
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider", 
            "TensorrtExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
        
        for p in priority:
            if p in available:
                providers.insert(0, p)
    except ImportError:
        pass
    
    return providers


def setup_torch_threads(config: CPUConfig) -> None:
    """Configura hilos de PyTorch / OpenMP / MKL."""
    import torch
    
    if config.num_threads > 0:
        torch.set_num_threads(config.num_threads)
        os.environ["OMP_NUM_THREADS"] = str(config.num_threads)
        os.environ["MKL_NUM_THREADS"] = str(config.num_threads)
    else:
        # Auto: usar todos los cores físicos
        import psutil
        physical = psutil.cpu_count(logical=False) or 4
        torch.set_num_threads(physical)
        os.environ["OMP_NUM_THREADS"] = str(physical)
        os.environ["MKL_NUM_THREADS"] = str(physical)


def export_yolo_to_onnx(
    model_path: str,
    output_path: str,
    input_shape: Tuple[int, int] = (640, 640),
    dynamic_batch: bool = True,
    simplify: bool = True,
) -> str:
    """
    Exporta modelo YOLO a ONNX.
    
    Args:
        model_path: Ruta al modelo .pt
        output_path: Ruta de salida .onnx
        input_shape: (H, W) de entrada
        dynamic_batch: Si True, permite batch size dinámico
        simplify: Si True, usa onnxsim para simplificar
    
    Returns:
        Ruta al modelo ONNX exportado
    """
    from ultralytics import YOLO
    import torch
    
    model = YOLO(model_path)
    
    # Exportar
    exported_path = model.export(
        format="onnx",
        imgsz=input_shape,
        dynamic=dynamic_batch,
        simplify=simplify,
        opset=12,
    )
    
    # Mover a ruta deseada si es diferente
    if Path(exported_path) != Path(output_path):
        import shutil
        shutil.move(exported_path, output_path)
    
    return output_path


def quantize_onnx_int8(
    model_path: str,
    output_path: str,
    calibration_data: Optional[List] = None,
) -> str:
    """
    Cuantiza modelo ONNX a INT8 para CPU.
    
    Requiere: pip install onnxruntime onnxruntime-quantization onnx
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType
    
    quantize_dynamic(
        model_input=model_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
        optimize_model=True,
    )
    
    return output_path


def create_onnx_session(
    model_path: str,
    providers: List[str],
    config: CPUConfig,
) -> "ort.InferenceSession":
    """Crea sesión ONNX Runtime optimizada."""
    import onnxruntime as ort
    
    sess_options = ort.SessionOptions()
    
    # Optimizaciones para CPU
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.enable_cpu_mem_arena = True
    sess_options.enable_mem_pattern = True
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    if config.num_threads > 0:
        sess_options.intra_op_num_threads = config.num_threads
        sess_options.inter_op_num_threads = config.num_threads
    
    # Crear sesión
    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
    
    return session


# === CONFIGURACIÓN POR DEFECTO AL IMPORTAR ===

# Aplicar overrides de entorno automáticamente
_DEFAULT_CONFIG = CPUConfig.from_env()
setup_torch_threads(_DEFAULT_CONFIG)

# Exportar instancia por defecto
default_config = _DEFAULT_CONFIG