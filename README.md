# KinePose · Caracterización de Movimientos en Rehabilitación Kinesiológica

> Proyecto de Procesamiento Digital de Imágenes (PDI) — Universidad Técnica Federico Santa María (UTFSM), Departamento de Electrónica.

## Integrantes del equipo

| Nombre              | Rol         |
| ------------------- | ----------- |
| Constanza Acosta    | 202330019-5 |
| Francisco González  | 202330029-2 |
| Manuel de la Hoz    | 202004064-8 |
| Ignacia Márquez     | 202030015-1 |
| Jossefa Zamora      | 201903029-9 |

## Objetivo

Apoyar el proceso de rehabilitación kinesiológica mediante visión por computador y procesamiento digital de imágenes (PDI), permitiendo procesar videos grabados con smartphone (sin marcadores físicos), estabilizar la cámara cuando sea necesario, estimar puntos articulares y ángulos clínicos (rodilla, cadera, hombro, codo y tronco), y comparar objetivamente distintas sesiones del paciente.

### Videos de prueba
- Carpeta de videos de prueba (SharePoint USM): https://usmcl-my.sharepoint.com/:f:/g/personal/cacosta_usm_cl/IgDeV0LYwfXhT4Fu2DaIbZLYAbBgRWjzC_tq7K3AzUXjYyA?e=RDHaSg

---

## Arquitectura Modular

```text
src/kinepose/
├── config.py                  # Configuración centralizada de rutas, protocolo y estabilización
├── schemas.py                 # Modelos Pydantic (pacientes, ejercicios, sesiones, jobs, comparaciones)
├── catalog/
│   └── classifier.py          # Etapa 1: inventario, clasificación por paciente/ejercicio/fecha y duplicados
├── pipeline/
│   ├── acquisition.py         # M1: carga, metadatos, protocolo RF1 y estimación de movimiento de cámara
│   ├── stabilization.py       # Estabilización 2D rígida parcial (Lucas-Kanade + RANSAC + suavizado)
│   ├── segmentation.py        # M2: PDI clásico (Otsu, morfología, SegmentadorFondo, ROI, métricas)
│   ├── pose.py                # M3: MediaPipe BlazePose, rotación, ángulos (tren inf. y sup.) y validación anatómica
│   ├── exercise_classifier.py # Clasificación biomecánica automática por firma angular y postura
│   ├── tracking.py            # M4: suavizado temporal (Savitzky-Golay / EMA), jitter y repeticiones
│   ├── comparator.py          # M5: normalización Spline 0–100%, DTW, alertas >10% y esqueletos 2D
│   ├── visualizer.py          # Video anotado clínico (H.264) y gráficos comparativos
│   └── runner.py              # Orquestador unificado M1 -> Estabilización -> M2 -> M3 -> M4 -> M5
├── storage/
│   └── repository.py          # Persistencia local en SQLite (data/kinepose.db)
└── api/
    ├── app.py                 # Servidor local FastAPI + frontend estático
    ├── jobs.py                # Procesamiento asíncrono con reporte de progreso por etapa
    └── routes/                # Endpoints REST: patients, sessions, comparisons
web/                           # Interfaz web local centrada en UI/UX clínica
scripts/                       # CLIs de clasificación de videos y evaluación de estabilización
tests/                         # Pruebas automatizadas con pytest
```

---

## Manual de Instalación y Uso Local

### 1. Instalar dependencias y el paquete en modo editable

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install --no-deps --no-build-isolation -e .
```

### 2. Iniciar la plataforma web local (API + Interfaz Clínica)

```bash
python3 -m kinepose
# o bien:
python3 main.py
```

Abre en tu navegador: `http://127.0.0.1:8000` (documentación interactiva de la API en `/docs`).

### 3. Herramientas CLI

- **Clasificar y catalogar videos (Etapa 1):**
  ```bash
  python3 scripts/clasificar_videos.py --local-dir data/raw_videos
  # o desde Google Drive (solo lectura):
  python3 scripts/clasificar_videos.py --drive-folder <FOLDER_ID>
  ```
- **Evaluar estabilización de video (antes vs. después):**
  ```bash
  python3 scripts/evaluar_estabilizacion.py --muestra data/raw_sample/ --salida data/eval_estabilizacion
  ```
- **Analizar un video individual:**
  ```bash
  python3 analizar_video.py sentadilla_sesion1.mp4 --angulo rodilla --estabilizar auto --salida salida/
  ```
- **Comparar dos sesiones procesadas:**
  ```bash
  python3 comparar.py --ref salida/sentadilla_sesion1 --act salida/sentadilla_sesion2 --salida comparacion/
  ```

### 4. Ejecutar pruebas automatizadas

```bash
pytest -v tests/
```
