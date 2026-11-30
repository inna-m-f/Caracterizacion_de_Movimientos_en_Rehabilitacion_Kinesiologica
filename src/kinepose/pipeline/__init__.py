"""Pipeline modular de Procesamiento Digital de Imágenes y Visión por Computador (M1–M5)."""
from .acquisition import (
    cargar_video,
    estimar_movimiento_camara,
    extraer_cuadros_rgb,
    leer_cuadro,
    medir_calidad_imagen,
    verificar_protocolo_captura,
)
from .stabilization import estabilizar_video

__all__ = [
    "cargar_video",
    "estimar_movimiento_camara",
    "extraer_cuadros_rgb",
    "leer_cuadro",
    "medir_calidad_imagen",
    "verificar_protocolo_captura",
    "estabilizar_video",
]
