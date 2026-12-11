# Multi-Object Tracking con ByteTrack (implementación propia)

Proyecto 5 del curso **EL7008 Procesamiento Avanzado de Imágenes** (Primavera 2026).
Implementación desde cero de **SORT** y de la asociación **BYTE** del paper
*ByteTrack: Multi-Object Tracking by Associating Every Detection Box* (Zhang et al., ECCV 2022),
evaluada en MOT17 con el protocolo *half-val* del paper, y extendida con compensación del
movimiento de cámara, un término de apariencia y un contador de cruces de línea.

## Contenido

| Parte | Qué hay |
|---|---|
| 1. Reproducción | Filtro de Kalman, IoU + algoritmo húngaro y ciclo de vida de tracks (SORT), y asociación en dos etapas (BYTE), evaluados en MOT17 half-val con TrackEval (MOTA, IDF1, HOTA) |
| 2. Desarrollo propio | Compensación del movimiento de cámara (homografía con ORB + RANSAC aplicada al estado del Kalman) y término de apariencia (embeddings ResNet-18 de ImageNet en la 1ª asociación) |
| 3. Experimentos | (1) SORT vs BYTE y sensibilidad a τ_high y τ_low; (2) aporte de CMC y apariencia en IDF1 y cambios de identidad; (3) video propio peatonal con contador de cruces de línea y sus casos de falla |

## Instalación

Requisitos: Python ≥ 3.10 y [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/m4rt1nschulz/Multi-Object-Tracking-ByteTrack.git
cd Multi-Object-Tracking-ByteTrack
uv sync                                   # crea .venv con todas las dependencias
git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval
uv run pytest                             # tests
```

Todo corre en CPU. Solo la extracción de detecciones YOLOX necesita GPU (Google Colab, T4). Los
pesos de YOLO11 (`yolo11n.pt`, videos nuevos) y de ResNet-18 (apariencia) se descargan solos la
primera vez.

## Datos

1. Descargar MOT17 desde https://motchallenge.net/data/MOT17/ y descomprimir `train/` en
   `data/MOT17/train/`.
2. Reorganizar en una carpeta por secuencia (las carpetas DPM/FRCNN/SDP comparten imágenes y GT;
   solo cambian las detecciones):
   ```bash
   uv run python scripts/reorganize_mot17.py
   ```
   Resultado: `data/MOT17/secuencias/<SEQ>/{img1/, gt/gt.txt, seqinfo.ini, det/{frcnn,dpm,sdp}.txt}`.
3. Detecciones YOLOX (las del paper): correr `notebooks/03_detecciones_yolox_ablation.ipynb` en
   Colab con GPU y descomprimir el zip resultante dentro de `data/MOT17/secuencias/`
   (agrega `det/yolox_ablation.txt` a cada secuencia). Se usa el modelo de *ablation* del repo
   oficial (entrenado solo con la primera mitad de MOT17 train), porque `bytetrack_x_mot17`
   vio la mitad de validación e infla las métricas.
4. Video propio (Parte 3.3): `data/videos/entrada_die_01.mov` (no versionado; 30 s a 60 FPS,
   personas entrando al edificio del DIE).

## Reproducir los resultados

```bash
# Parte 1: SORT vs BYTE en MOT17 half-val
uv run python scripts/run_tracker.py --seqs all --tracker sort --source yolox_ablation --split val_half --out results/sort
uv run python scripts/run_tracker.py --seqs all --tracker byte --source yolox_ablation --split val_half --out results/byte
uv run python scripts/evaluate.py --results results --trackers sort byte --per-seq

# Parte 3.1 y 3.2: todos los experimentos (tablas CSV + figuras PNG en results/experimentos/)
# (siempre re-corre el tracking; --reuse se salta las configuraciones ya corridas)
uv run python scripts/experiments.py --exp all --source yolox_ablation

# Casos de falla en MOT17 (cambios de identidad: imágenes + resumen en <results>/casos_falla/)
uv run python scripts/failure_cases.py --results results/byte

# Verificación del detector: qué clases del GT de MOT17 calzan con las detecciones
uv run python scripts/check_detections.py --source yolox_ablation

# Reproducción de la Fig. 4 del paper: detecciones bajas que son personas vs las que usa BYTE
uv run python scripts/low_score_analysis.py --source yolox_ablation

# Parte 2: re-identificación por IoU vs apariencia según los frames de separación (results/apariencia_reid/)
uv run python scripts/plot_appearance_example.py --mode stats
# Parte 2: efecto de la CMC en la predicción del Kalman por secuencia (results/cmc/cmc.csv)
uv run python scripts/plot_cmc_example.py --mode stats

# Figuras para la presentación y el informe (results/figuras/)
uv run python scripts/make_diagrams.py                 # pipeline, BYTE, embedder y CMC (PNG + PDF)
uv run python scripts/find_highlights.py --part byte   # frames donde BYTE sigue a más personas que SORT
uv run python scripts/find_highlights.py --part cmc    # cambios de identidad que la CMC evita
uv run python scripts/find_highlights.py --part app    # cambios de identidad que la apariencia evita

# Tablas del informe (informe/tablas/*.tex), generadas desde los CSV de results/ (sin números a mano)
uv run python scripts/make_tables.py

# Parte 3.3: video propio (entrada del DIE, 60 FPS, personas) con conteo SORT vs BYTE
uv run python scripts/track_video.py --video data/videos/entrada_die_01.mov --classes person \
    --stride 2 --line 620 620 980 980 --save results/video_propio/entrada_die_01_demo.mp4 \
    --events results/video_propio/entrada_die_01_cruces.csv
```

`--source yolox_ablation` es la fuente por defecto de todos los scripts. Las homografías (CMC) y
los embeddings de apariencia se calculan una vez y quedan en `results/cache/`; la caché se
identifica por secuencia, fuente y frames (no por el contenido del archivo de detecciones), así
que si alguna vez se regeneran las detecciones hay que borrar `results/cache/`.

## Resultados (Parte 1)

MOT17 *half-val* (7 secuencias de train, segunda mitad), detecciones YOLOX-X del modelo de
*ablation*, sin interpolación. Se regeneran con los comandos de la sección anterior.

| Tracker | MOTA | IDF1 | HOTA | IDs | Paper (MOTA / IDF1 / IDs) |
|---|---|---|---|---|---|
| SORT | 76.6 | 77.2 | 65.9 | 249 | 74.6 / 76.9 / 291 |
| BYTE | 77.9 | 78.2 | 66.9 | 235 | 76.6 / 79.3 / 159 |

Decisiones no especificadas en el texto del paper (medidas en el experimento `detalles`):
en la 2ª asociación de BYTE participan solo los tracks que venían siendo seguidos (no los
perdidos) y se exige IoU ≥ 0.5; un track nuevo requiere score ≥ τ_high + 0.1. El SORT de esta
implementación comparte el filtro de Kalman y el ciclo de vida con BYTE (solo difiere la 2ª
asociación), por eso es más fuerte que el SORT original usado como línea base en el paper.

## Resultados (Partes 2 y 3)

Mismo protocolo. IDF1 / cambios de identidad (IDs); "cámara móvil" = MOT17-05, 10, 11 y 13.

| Configuración | Todas | Cámara fija | Cámara móvil |
|---|---|---|---|
| SORT | 77.2 / 249 | 80.5 / 134 | 69.8 / 115 |
| BYTE | 78.2 / 235 | 81.1 / 132 | 71.6 / 103 |
| BYTE + CMC | 79.8 / 249 | 81.6 / 130 | 75.8 / 119 |
| BYTE + apariencia | 78.5 / 205 | 81.5 / 123 | 71.7 / 82 |
| BYTE + CMC + apariencia | 80.1 / 223 | 81.9 / 116 | 76.1 / 107 |

Las figuras y tablas de cada experimento (sensibilidad a τ_high y τ_low, componentes, peso de
la apariencia, variantes de la 2ª asociación y escalera de decisiones de implementación) se
generan en `results/experimentos/yolox_ablation/`.

Verificación del detector (`check_detections.py`): de las detecciones con score > 0.6, el 97.7 %
corresponde a personas del GT y ninguna a vehículos; de las detecciones bajas (0.1–0.6), el 44.9 %
son personas (en general ocluidas) y el 55 % no corresponde a nada (fondo). Entre las detecciones
bajas que BYTE usa, la fracción de personas sube en todas las secuencias (p. ej. MOT17-02:
36.7 % → 65.2 %), como en la Fig. 4 del paper (`low_score_analysis.py`).

Video propio (entrada del DIE, conteo manual: 5 cruces = 4 hacia la puerta + 1 saliendo): BYTE
cuenta 4 y SORT 3. Casos de falla: una persona que sale y otra que entra por el mismo borde de la
imagen comparten el id (el cruce de la segunda no se cuenta, en ambos trackers), y una persona
ocluida dentro de un grupo solo la sigue BYTE (gracias a las detecciones de score bajo).

Conteo en MOT17-09 (frames 1–300, `--line 960 400 960 1080`, real calculado con el GT recortado a
la imagen): real 11 (9 in, 2 out), BYTE 8 (6 in, 2 out), SORT 7 (5 in, 2 out). BYTE pierde una
entrada por oclusión total al cruzar y dos por transferencia de id en el borde izquierdo (quienes
salen de la imagen, ya contados como "out", ceden su id a quienes entran por ahí).

## Demos

Todas las demos se lanzan desde un menú (`uv run python scripts/demo.py`; `--list` muestra los
comandos). También se pueden correr directo:

```bash
uv run python scripts/plot_kalman_example.py                       # filtro de Kalman (sintético)
uv run python scripts/plot_kalman_example.py --mode mot17          # Kalman sobre un peatón real (MOT17-09, id 12)
uv run python scripts/plot_matching_example.py                     # casos del algoritmo húngaro
uv run python scripts/plot_matching_example.py --mode tracker      # el húngaro dentro de BYTE, frame a frame
uv run python scripts/plot_appearance_example.py                   # qué "ve" el embedder (similitud entre recortes)
uv run python scripts/plot_cmc_example.py                          # homografía: puntos, alineación y efecto en el Kalman
uv run python scripts/run_tracker.py --seqs MOT17-02 --tracker both --show --show-low   # SORT vs BYTE lado a lado
uv run python scripts/run_tracker.py --seqs MOT17-10 --tracker byte --split val_half --cmc --show
uv run python scripts/track_video.py --video mi_video.mp4 --classes car motorcycle bus truck
uv run python scripts/video_to_frames.py --video mi_video.MOV   # plan B: video -> mi_video_frames/img1 + seqinfo.ini
```

En la demo del Kalman la oclusión es simulada (`--occlusion`, frames sin detección). Esa demo, el
modo `tracker` del húngaro (cajas predichas por el Kalman, detecciones y pares de la 1ª y 2ª
asociación en cada frame) y `run_tracker.py --show` se recorren frame a frame con las flechas ← →
(espacio: reproducir / pausar; `--start` elige el primer frame). En `run_tracker.py --tracker both`
los números de id de SORT y BYTE no se corresponden (cada tracker numera por su cuenta).

`track_video.py` muestra SORT y BYTE lado a lado sobre las mismas detecciones, con un contador de
cruces de línea cada uno (la línea se define con dos clics o con `--line x1 y1 x2 y2`; dos flechas
sobre ella indican qué dirección se cuenta como "in" y cuál como "out"). Si la entrada es la carpeta
`img1` de una secuencia MOT17, también muestra el conteo real calculado con el ground truth. Con
`--review` procesa todo primero y luego se recorre frame a frame con las flechas (para revisar
errores de conteo); sin `--review` corre en vivo. Para videos a 60 FPS conviene `--stride 2`; la
vida de un track perdido se define en segundos (`--lost-seconds`, 1 s por defecto) y
`--events cruces.csv` guarda cada cruce para compararlo con un conteo manual.

`track_video.py` lee directamente archivos `.mp4` y `.mov` (la extensión puede ir en mayúsculas).
Como plan B, `video_to_frames.py` convierte un video en una carpeta con la estructura de MOT17
(`img1/000001.jpg…` y `seqinfo.ini` con los FPS), que `track_video.py --video <carpeta>/img1` lee
con los FPS correctos; a ~60 FPS guarda 1 de cada 2 frames. En el menú, la opción "video nuevo"
acepta un video o una carpeta convertida, y la opción "convertir" hace la conversión.

## Estructura

```
src/
├── tracker/        kalman_filter.py, matching.py, track.py, sort.py, byte_tracker.py
├── cmc/            camera_motion.py      (homografía entre frames y transformación del estado)
├── appearance/     embedder.py           (embeddings ResNet de cada detección)
├── detection/      yolo_detector.py      (detector COCO para videos nuevos)
├── utils/          boxes.py, mot_io.py, sequence.py, splits.py, visualization.py,
│                   detection_check.py, player.py (navegación con teclado de las demos),
│                   video_io.py (video -> carpeta de imágenes con formato MOT17)
├── counting.py     contador de cruces de línea
├── failure_analysis.py  detección de cambios de identidad contra el GT (casos de falla)
├── pipeline.py     correr un tracker sobre una secuencia (con caché de CMC y embeddings)
└── evaluation.py   GT half-val + TrackEval
scripts/            demos (demo.py = menú), ejecución, evaluación, experimentos, figuras y tablas
tests/              tests con pytest (153; uno o más archivos por módulo)
notebooks/          exploración de datos y extracción de detecciones en Colab
```

## Procedencia del código

| Archivo(s) | Procedencia |
|---|---|
| `src/tracker/*` (Kalman, IoU, asignación, ciclo de vida, SORT, BYTE) | **Nuevo** (implementación propia; no se copió código de `ifzhang/ByteTrack`) |
| `src/cmc/*` (estimador, máscara de personas, transformación del estado), `src/appearance/*` | **Nuevo** (Parte 2) |
| `src/counting.py`, `src/failure_analysis.py` | **Nuevo** (Parte 3) |
| `src/utils/*`, `src/pipeline.py`, `src/evaluation.py`, `scripts/*` (incluye `demo.py`, `video_to_frames.py`, `find_highlights.py`, `make_diagrams.py`, `make_tables.py`, `plot_*_example.py`), `tests/*` | **Nuevo** |
| Asignación lineal (algoritmo húngaro) | Librería **scipy** (`scipy.optimize.linear_sum_assignment`) |
| ORB, emparejamiento de descriptores y `findHomography` con RANSAC | Librería **OpenCV** |
| Arquitectura y pesos ResNet | Librería **torchvision** (pesos ImageNet) |
| `src/detection/yolo_detector.py` | **Nuevo** (envoltorio); el detector es **Ultralytics YOLO** (terceros) |
| `third_party/TrackEval` | **Terceros, sin modificar** ([TrackEval](https://github.com/JonathonLuiten/TrackEval)); `src/evaluation.py` recrea los alias `np.float/np.int/np.bool` que necesita con numpy ≥ 1.24 |
| `notebooks/02_*.ipynb`, `notebooks/03_*.ipynb` | Usan el repositorio oficial de ByteTrack (**terceros**: clase `Predictor`, exp y pesos YOLOX) solo para extraer detecciones |
| `notebooks/01_exploracion_datos.ipynb` | **Nuevo** |

## Uso de IA

El código se desarrolló con apoyo de asistentes de IA (Gemini y Claude Code). El detalle de los
prompts, las correcciones realizadas y la evaluación crítica está en el anexo del informe.
