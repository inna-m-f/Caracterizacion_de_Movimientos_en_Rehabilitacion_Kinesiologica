# KinePose — Caracterización de movimientos en rehabilitación kinesiológica

> Proyecto de Procesamiento Digital de Imágenes — Universidad Técnica Federico Santa María (USM 2026-2)

Sistema basado en procesamiento digital de imágenes y visión por computador para apoyar la evaluación y seguimiento del movimiento durante ejercicios de rehabilitación kinesiológica. Permite detectar y seguir puntos articulares en video, calcular ángulos y rangos de movimiento (ROM), comparar sesiones a lo largo del tiempo y gestionar fichas clínicas y envíos desde una interfaz web local (modo **Kinesiólogo** y **Portal del paciente**).

## Integrantes del equipo

| Nombre | Rol |
| --- | --- |
| Constanza Acosta | 202330019-5 |
| Francisco González | 202330029-2 |
| Manuel de la Hoz | 202004064-8 |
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

## Videos de prueba

- Repositorio compartido de videos de prueba: https://usmcl-my.sharepoint.com/:f:/g/personal/cacosta_usm_cl/IgDeV0LYwfXhT4Fu2DaIbZLYAbBgRWjzC_tq7K3AzUXjYyA?e=RDHaSg

## Manual de instalación y uso

- Ver [`docs/KinePose_H3_Manual.pdf`](docs/KinePose_H3_Manual.pdf)


Nuestro objetivo con este proyecto es lograr dar apoyo al proceso de rehabilitación de los pacientes de los kinesiólogos permitiéndoles 
a ambas partes lograr sostener un control sobre la evolución de la recuperación del paciente, provocándole al paciente una respuesta tangible sobre su propio progreso y permitiendo que de forma consciente continúe con su rehabilitación. Todo esto se realizará mediante un programa con visión de computador y nuestros conocimientos adquiridos en el ramo de procesamiento digital de imágenes junto con otras aplicaciones de conocimientos vistos a lo largo de nuestra trayectoria estudiantil como para el diseño de las interfaces del usuario. 

### Videos de prueba:

https://usmcl-my.sharepoint.com/:f:/g/personal/cacosta_usm_cl/IgDeV0LYwfXhT4Fu2DaIbZLYAbBgRWjzC_tq7K3AzUXjYyA?e=RDHaSg 

