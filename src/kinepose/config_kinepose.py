"""
Configuración INTERNA de KinePose (Iteración 1).

Decisión de diseño (retroalimentación del Hito 2): el kinesiólogo NO ajusta umbrales de
procesamiento (ni binarización 0-255, ni confianzas de MediaPipe, ni filtros). Solo elige
paciente, ejercicio y video. Todos los parámetros técnicos viven aquí, documentados, y se
copian al archivo registro.json de cada sesión para que cada resultado sea reproducible.

Si el equipo cambia un valor, debe anotarlo en la bitácora y subir VERSION_PIPELINE.
"""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
DATA_VIDEOS_DIR = os.path.join(PROJECT_ROOT, "data", "videos")
MODELOS_DIR = os.path.join(PROJECT_ROOT, "modelos")


VERSION_PIPELINE = "0.6.0-final"

PARAMETROS = {
    # --- M1: lectura ---
    "fps_analisis_max": 30.0,       # videos de 60 fps se submuestrean a ~30 fps (protocolo: 30 fps)
    "lado_mayor_max_px": 1280,      # reescalado antes de MediaPipe (1080p no aporta: el modelo trabaja a 256 px)

    # --- M2: entrada a MediaPipe ---
    # "rgb_completo" | "roi_pose" | "mascara_m2" | "roi_m2" (ver m2_segmentacion.EntradaM3).
    # Iteración 1: RGB completo. La elección se evalúa en la Iteración 2 (docs/ITERACION_2.md).
    "entrada_m3": "rgb_completo",
    "roi_pose": {"margen": 0.30, "alpha": 0.35, "vis_min": 0.3, "lado_min_frac": 0.25},

    # --- M3: MediaPipe Pose ---
    "modelo_complejidad": 1,                       # backend legacy: 0 lite, 1 full, 2 heavy
    "ruta_modelo_tasks": "modelos/pose_landmarker_full.task",   # backend Tasks (mediapipe >= 0.10.31)
    "min_confianza_deteccion": 0.5,
    "min_confianza_seguimiento": 0.5,
    "min_presencia": 0.5,
    "visibilidad_min": 0.5,         # un landmark con menor visibilidad no se usa para medir
    "persona_min_pct": 5,           # [It5] bajo este % de cuadros con persona el video se rechaza (no crea sesión)
    "estabilizacion": "auto",       # [It6] "auto" (si la cámara se movió), "siempre" o "no"
    "muestras_orientacion": 24,     # cuadros usados para elegir la rotación en ejercicios acostados

    # --- M4: seguimiento temporal ---
    "ema_tau_s": 0.10,              # constante de tiempo de la EMA (a = 1 - exp(-dt/tau) ~ 0.28 a 30 fps)
    "hueco_max_s": 0.5,             # huecos más largos reinician la EMA
    "salto_centro_max_torsos_s": 7.5,   # velocidad máxima plausible del centro del cuerpo
    "salto_angulo_max_grados_s": 900.0, # velocidad angular máxima plausible (30°/cuadro a 30 fps)
    "tolerancia_proporcion_segmentos": 0.35,

    # --- Repeticiones (experimental) ---
    "prominencia_rep_grados": 15.0,     # (Iteración 1, ya no se usa en el pipeline)
    "dist_min_rep_s": 1.0,
    "dur_min_rep_s": 1.0,
    # Iteración 3: m3_pose.segmentar_repeticiones (prominencia relativa al rango, sin pausas)
    "rep_prominencia_min": 8.0,         # grados
    "rep_prominencia_rel": 0.4,         # fracción del rango p5-p95 del ángulo principal
    "rep_umbral_reposo": 0.10,          # la repetición empieza/termina al 10 % de su amplitud sobre el reposo

    # --- M5: comparación de sesiones (regla EXPERIMENTAL del Hito 2, no diagnóstica) ---
    "alerta_umbral_pct": 10.0,
    "alerta_dif_min_grados": 5.0,       # además del 10 %, la diferencia debe superar el error típico 2D
    "alerta_dif_min_s": 0.5,

    # --- Protocolo ---
    "camara_fija_p95_pct": 0.5,     # desplazamiento global p95 (% del ancho) para considerar cámara fija
    "razon_hombros_tronco_frontal": 0.45,   # ancho hombros / largo tronco > umbral => vista frontal
    # Iteración 2: con los 4 videos, el sujeto ocupó 0,41-0,48 del lado mayor del cuadro, salvo el de
    # colchoneta (0,29), que fue el de peor jitter de rodilla. Umbral experimental para advertir.
    "tamano_sujeto_min": 0.35,
}

# Ángulos 2D en convención clínica (ver m3_pose.angulo_clinico). No equivalen a goniometría validada.
DEF_ANGULOS = {
    "rodilla": {"nombre": "Flexión de rodilla", "tipo": "flexion", "puntos": ("cadera", "rodilla", "tobillo")},
    "cadera": {"nombre": "Flexión de cadera", "tipo": "flexion", "puntos": ("hombro", "cadera", "rodilla")},
    "tronco": {"nombre": "Inclinación del tronco", "tipo": "inclinacion_vertical", "puntos": ("cadera", "hombro")},
    "hombro": {"nombre": "Elevación del brazo", "tipo": "interno", "puntos": ("cadera", "hombro", "codo")},
    "codo": {"nombre": "Flexión de codo", "tipo": "flexion", "puntos": ("hombro", "codo", "muneca")},
}

# Pares de segmentos para la validación anatómica de proporciones (índices BlazePose)
PARES_SEGMENTOS = {
    "pierna": {"izq": ((23, 25), (25, 27)), "der": ((24, 26), (26, 28))},   # muslo / pierna
    "brazo": {"izq": ((11, 13), (13, 15)), "der": ((12, 14), (14, 16))},    # brazo / antebrazo
}

# Catálogo de ejercicios. El usuario solo elige la clave (o el nombre en la interfaz).
#   vista: plano de grabación esperado ("lateral" = sagital)
#   posicion: "de_pie" o "decubito" (acostado: se prueba automáticamente girar el cuadro 90°)
#   lateralidad: "lado_visible" (se analiza el lado más visible) o "bilateral" (ambos lados)
#   tipo_rep: el máximo esfuerzo es un "pico" (el ángulo sube) en la convención clínica
EJERCICIOS = {
    "sentadilla": {
        "nombre": "Sentadilla", "vista": "lateral", "posicion": "de_pie", "lateralidad": "lado_visible",
        "angulos": ["rodilla", "cadera", "tronco"], "principal": "rodilla", "segmentos": ["pierna"],
    },
    "elevacion_pierna_colchoneta": {
        "nombre": "Elevación de pierna en colchoneta", "provisional": True, "vista": "lateral", "posicion": "decubito",
        "lateralidad": "lado_visible", "angulos": ["cadera", "rodilla"], "principal": "cadera",
        "segmentos": ["pierna"],
    },
    "aro_frontal": {
        "nombre": "Ejercicio con aro (vista frontal)", "provisional": True, "vista": "frontal", "posicion": "de_pie",
        "lateralidad": "bilateral", "angulos": ["hombro", "codo"], "principal": "codo", "segmentos": ["brazo"],
    },
    "balon_lateral": {
        "nombre": "Elevación de balón (vista lateral)", "provisional": True, "vista": "lateral", "posicion": "de_pie",
        "lateralidad": "lado_visible", "angulos": ["hombro", "codo", "tronco"], "principal": "hombro",
        "segmentos": ["brazo"],
    },
}

# [Iteración 6] Ejercicios genéricos por articulación (los usa la detección automática cuando ningún
# ejercicio del catálogo calza; adaptados de la rama dev-hito-3). El kinesiólogo los puede renombrar.
EJERCICIOS_GENERICOS = {
    "flexion_rodilla": {"nombre": "Flexión / extensión de rodilla", "vista": "lateral", "posicion": "de_pie",
                        "lateralidad": "lado_visible", "angulos": ["rodilla", "cadera", "tronco"],
                        "principal": "rodilla", "segmentos": ["pierna"], "generico": True},
    "flexion_cadera": {"nombre": "Elevación / flexión de cadera", "vista": "lateral", "posicion": "de_pie",
                       "lateralidad": "lado_visible", "angulos": ["cadera", "rodilla", "tronco"],
                       "principal": "cadera", "segmentos": ["pierna"], "generico": True},
    "elevacion_hombro": {"nombre": "Elevación / flexión de hombro", "vista": "lateral", "posicion": "de_pie",
                         "lateralidad": "lado_visible", "angulos": ["hombro", "codo", "tronco"],
                         "principal": "hombro", "segmentos": ["brazo"], "generico": True},
    "flexion_codo": {"nombre": "Flexión / extensión de codo", "vista": "lateral", "posicion": "de_pie",
                     "lateralidad": "lado_visible", "angulos": ["codo", "hombro"], "principal": "codo",
                     "segmentos": ["brazo"], "generico": True},
    "inclinacion_tronco": {"nombre": "Control / inclinación de tronco", "vista": "lateral", "posicion": "de_pie",
                           "lateralidad": "lado_visible", "angulos": ["tronco", "cadera"], "principal": "tronco",
                           "segmentos": [], "generico": True},
}

AVISO_CLINICO = ("Resultados de un prototipo académico de apoyo. Ángulos 2D estimados con MediaPipe "
                 "sobre video; no son mediciones goniométricas validadas ni constituyen diagnóstico. "
                 "Deben ser interpretados por el kinesiólogo.")
