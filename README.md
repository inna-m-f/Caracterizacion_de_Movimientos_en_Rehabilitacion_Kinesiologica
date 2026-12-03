# KinePose — Caracterización de movimientos en rehabilitación kinesiológica

> Proyecto de Procesamiento Digital de Imágenes — Universidad Técnica Federico Santa María (USM 2026-2)

Sistema basado en procesamiento digital de imágenes y visión por computador para apoyar la evaluación y seguimiento del movimiento durante ejercicios de rehabilitación kinesiológica. Permite detectar y seguir puntos articulares en video, calcular ángulos y rangos de movimiento (ROM), comparar sesiones a lo largo del tiempo y gestionar fichas clínicas y envíos desde una interfaz web local (modo **Kinesiólogo** y **Portal del paciente**).

> **Alcance del prototipo:** KinePose es un prototipo académico de apoyo a la evaluación kinesiológica. Los ángulos son estimaciones 2D a partir de video con MediaPipe (no equivalen a goniometría validada ni constituyen diagnóstico) y deben ser interpretados por un profesional. La ejecución es 100% local (`127.0.0.1:8766`): los videos y resultados no salen del computador.

## Funcionalidades y métricas

- **Modos de uso en interfaz web local:**
  - **Kinesiólogo:** gestión de fichas de pacientes, historial y evolución, registro de sesiones con verificación de protocolo, comparación visual entre sesiones con observaciones y catálogo editable de ejercicios.
  - **Portal del paciente:** consulta de ejercicios asignados, instrucciones de grabación y carga/grabación de video para envío al kinesiólogo.
- **Ejercicios y ángulos 2D soportados:** catálogo base (*Sentadilla*, *Elevación de pierna en colchoneta*, *Ejercicio con aro frontal* y *Elevación de balón lateral*), más detección automática sobre ejercicios genéricos por articulación (**flexión de rodilla**, **flexión de cadera**, **inclinación del tronco**, **elevación de hombro** y **flexión de codo**).
- **Métricas y salidas por sesión:** conteo y segmentación de repeticiones, ángulos articulares, rango de movimiento (ROM), verificación de condiciones de captura (estabilidad de cámara, orientación y tamaño del sujeto) y video anotado.
- **Comparación inter-sesión (M5):** normalización de ciclos `0–100 %`, alineamiento temporal DTW, alertas experimentales de variación (`> 10 %` y `≥ 5°`) y exportación de informe en PDF.

## Arquitectura del pipeline PDI

```mermaid
flowchart LR
    M1["M1: Adquisición y validación"] --> STAB["Estabilización 2D (auto)"]
    STAB --> M2["M2: Segmentación PDI"]
    STAB --> M3["M3: Estimación de pose 2D"]
    M3 --> M4["M4: Tracking temporal y corrección L/R"]
    M4 --> DET["Detección de ejercicio y ROM"]
    DET --> M5["M5: Comparación inter-sesión (DTW) e informe PDF"]
```

![Ejemplo del pipeline PDI sobre sentadilla](docs/videos_demostracion/pipeline_sent1.png)

## Integrantes del equipo

| Nombre | Rol |
| --- | --- |
| Constanza Acosta | 202330019-5 |
| Francisco González | 202330029-2 |
| Manuel De La Hoz | 202004064-8 |
| Ignacia Márquez | 202030015-1 |
| Jossefa Zamora | 201903029-9 |

## Requisitos

- Python **3.10, 3.11 o 3.12** (con Python 3.13+ no funciona `mediapipe==0.10.21`).
- Conexión a internet solo la primera vez, para instalar las dependencias.

## Instalación y uso

### Opción 1: Uso rápido en Windows (scripts `.bat`)

El detalle paso a paso con capturas se encuentra en [`docs/KinePose_H3_Manual.pdf`](docs/KinePose_H3_Manual.pdf).

1. `scripts\instalar_kinepose.bat`: ejecutar solo la primera vez. Crea `.venv` e instala `requirements.txt` y el paquete `kinepose`.
2. `scripts\probar_kinepose.bat`: ejecuta la suite de pruebas y procesa el video de ejemplo `data\videos\sentadilla_sesion1.mp4`.
3. `scripts\abrir_kinepose.bat`: inicia el servidor local y abre la interfaz en `http://127.0.0.1:8766` (permite alternar entre **Kinesiólogo** y **Portal del paciente**).

Utilidades adicionales:
- `scripts\procesar_video.bat`: procesa un video por consola (también permite arrastrar un video sobre el archivo).
- `scripts\comparar_sesiones.bat`: compara dos sesiones de un paciente desde consola.

### Opción 2: Desde la consola (Windows / macOS / Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -e .

# Iniciar interfaz web local (http://127.0.0.1:8766)
python -m kinepose.servidor_kinepose

# Procesar un video por CLI
python -m kinepose data/videos/sentadilla_sesion1.mp4 --paciente P001 --ejercicio sentadilla --fecha 2026-11-20

# Ejecutar pruebas
pytest tests -q
```

## Estructura del repositorio

| Ruta | Descripción |
| --- | --- |
| `src/kinepose/` | Paquete principal: módulos `m1`–`m5`, estabilización 2D, detección automática de ejercicio, catálogo editable, pipeline, CLI y servidor local HTTP |
| `web/index.html` | Interfaz web clínica (Kinesiólogo + Portal del paciente) |
| `scripts/` | Lanzadores `.bat` para instalación, pruebas y uso diario en Windows |
| `tests/` | Pruebas unitarias y de integración (Iteraciones 1 a 6) |
| `data/videos/` | Video de ejemplo (`sentadilla_sesion1.mp4`) |
| `docs/` | Manual de usuario (`KinePose_H3_Manual.pdf`), entrevistas a kinesiólogos, mockups y material demostrativo |
| `notebooks/` | Notebooks de calibración PDI y segmentación |
| `demo/` | Scripts de evaluación sintética IoU de segmentación (M2) |
| `modelos/` | Carpeta para modelos de MediaPipe Tasks (`>= 0.10.31`) |

> Los resultados generados se guardan en `resultados/` y los videos subidos en `entradas/`. Ambas carpetas contienen datos de pacientes y están excluidas de Git en `.gitignore`.

## Documentación y recursos

- **Manual de instalación y uso:** [`docs/KinePose_H3_Manual.pdf`](docs/KinePose_H3_Manual.pdf)
- **Videos de prueba:** https://drive.google.com/drive/folders/1k1swwWdNGlPPjw3bkmPwPUYuQfG4njZg?usp=share_link

