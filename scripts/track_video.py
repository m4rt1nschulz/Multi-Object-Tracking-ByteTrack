"""Tracking + conteo de cruces de línea en un video cualquiera (demo en vivo).

Pipeline: detector YOLO (COCO, terceros) -> SORT y/o BYTE (propios) -> contador de línea (propio).
Con --tracker both se muestran SORT y BYTE lado a lado sobre las MISMAS detecciones, cada uno con
su contador: es la comparación que pide la demo mínima.

Entrada: archivo de video, carpeta de imágenes (p. ej. una secuencia MOT17) o índice de webcam.
Línea: --line x1 y1 x2 y2 (en píxeles del video original); si no se da, se elige con dos clics
sobre el primer frame (o se usa una línea horizontal a media altura con --no-window).
Sobre la línea se dibujan dos flechas: hacia dónde se cuenta "in" y hacia dónde "out".

Si la entrada es la carpeta img1 de una secuencia MOT17 (tiene gt/gt.txt) y se cuentan personas,
se muestra también el conteo REAL calculado con el ground truth ("real (GT)"), para comparar.

Modos:
    en vivo (por defecto): procesa y muestra cada frame a medida que avanza (la demo).
        Teclas: espacio pausar / seguir, q / ESC salir.
    --review: procesa todo el video primero (muestra el progreso) y después se navega con el
        teclado como las otras demos: espacio, flechas izquierda / derecha, q. Sirve para volver
        al momento de un error de conteo y mirarlo frame a frame. No funciona con webcam.

Uso (desde la raíz del repo):
    uv run python scripts/track_video.py --video mi_video.mp4 --classes car motorcycle bus truck
    uv run python scripts/track_video.py --video data/MOT17/secuencias/MOT17-09/img1 --classes person
    uv run python scripts/track_video.py --video data/MOT17/secuencias/MOT17-09/img1 --classes person \
        --line 960 400 960 1080 --max-frames 300 --review
    uv run python scripts/track_video.py --video 0 --classes person            # webcam
    uv run python scripts/track_video.py --video mi_video.mp4 --tracker byte --cmc --save salida.mp4
    uv run python scripts/track_video.py --video video_60fps.mp4 --stride 2 --events cruces.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cmc.camera_motion import CameraMotionEstimator  # noqa: E402
from src.counting import LineCounter, anchor_point, in_direction  # noqa: E402
from src.detection.yolo_detector import COCO_CLASSES, YoloDetector  # noqa: E402
from src.pipeline import build_tracker  # noqa: E402
from src.utils.player import play  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.visualization import AMARILLO, BLANCO, GRIS, Visualizer  # noqa: E402

WINDOW = "Tracking + conteo (espacio: pausa, q: salir)"
WINDOW_REVIEW = "Tracking + conteo - revision (espacio: pausa, flechas: frame a frame, q: salir)"


# ----------------------------------------------------------------- entrada
class FrameSource:
    """Itera frames BGR de un video, una carpeta de imágenes o una webcam; read(k) da el frame k."""

    def __init__(self, spec):
        self.images = None
        self.cap = None
        self.is_webcam = spec.isdigit()
        path = Path(spec)
        if self.is_webcam:
            self.cap = cv2.VideoCapture(int(spec))
            self.fps = 30.0
        elif path.is_dir():
            self.images = sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
            self.fps = 30.0
            info = path.parent / "seqinfo.ini"                  # secuencia MOT17: FPS real
            if info.exists():
                self.fps = float(MOTSequence(path.parent).info["frame_rate"])
        else:
            self.cap = cv2.VideoCapture(str(path))
            if not self.cap.isOpened():
                sys.exit(f"No se pudo abrir el video {path}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def __iter__(self):
        if self.images is not None:
            for p in self.images:
                yield cv2.imread(str(p))
            return
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            yield frame

    def read(self, k):
        """Frame k (desde 0), para revisar después de procesar. No vale para webcam."""
        if self.images is not None:
            return cv2.imread(str(self.images[k]))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = self.cap.read()
        return frame


def gt_sequence(spec, classes):
    """MOTSequence si la entrada es la carpeta img1 de una secuencia con GT y se cuentan personas."""
    path = Path(spec)
    if not path.is_dir() or classes != ["person"] or not (path.parent / "gt" / "gt.txt").exists():
        return None
    return MOTSequence(path.parent)


def pick_line(frame, scale):
    """Dos clics sobre el primer frame definen la línea (en coordenadas originales)."""
    points = []
    img = cv2.resize(frame, None, fx=scale, fy=scale)
    title = "Haz 2 clics para definir la linea de conteo (luego cualquier tecla)"

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x / scale, y / scale))
            cv2.circle(img, (x, y), 5, AMARILLO, -1)
            if len(points) == 2:
                p1 = tuple(int(v * scale) for v in points[0])
                cv2.line(img, p1, (x, y), AMARILLO, 2)
            cv2.imshow(title, img)

    cv2.imshow(title, img)
    cv2.setMouseCallback(title, on_click)
    while len(points) < 2:
        if cv2.waitKey(50) & 0xFF in (ord("q"), 27):
            sys.exit("Sin línea de conteo")
    cv2.waitKey(0)
    cv2.destroyWindow(title)
    return points


# ------------------------------------------------------------------ dibujo
def draw_counting_line(img, a, b):
    """La línea de conteo y dos flechas desde su centro: hacia dónde se cuenta "in" y "out"."""
    a_i, b_i = tuple(int(v) for v in a), tuple(int(v) for v in b)
    cv2.line(img, a_i, b_i, AMARILLO, 4)
    mid = (np.array(a) + np.array(b)) / 2
    n = in_direction(a, b)
    length = max(90, 0.1 * max(img.shape[:2]))
    # acortar si alguna flecha (más su texto) se saldría de la imagen, p. ej. con la línea cerca del borde
    h_img, w_img = img.shape[:2]
    margin = 70
    for sign in (1, -1):
        for coord, size in ((0, w_img), (1, h_img)):
            step = sign * n[coord]
            if step > 1e-6:
                length = min(length, (size - margin - mid[coord]) / step)
            elif step < -1e-6:
                length = min(length, (mid[coord] - margin) / -step)
    length = max(length, 30)
    for sign, label in ((1, "in"), (-1, "out")):
        p0 = tuple(int(v) for v in mid)
        tip = tuple(int(v) for v in mid + sign * length * n)
        cv2.arrowedLine(img, p0, tip, (0, 0, 0), 11, tipLength=0.3)      # borde negro
        cv2.arrowedLine(img, p0, tip, AMARILLO, 5, tipLength=0.3)
        pos = tuple(int(v) for v in mid + sign * (length + 40) * n + np.array([-25 if sign > 0 else -40, 12]))
        cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 9, cv2.LINE_AA)
        cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.6, AMARILLO, 4, cv2.LINE_AA)


def draw_panel(vis, frame, title, state, dets, line, args, scale, gt, info):
    """Un panel: detecciones bajas, tracks, cruces y línea a tamaño completo; el texto se escribe
    después de reducir la imagen (así se lee)."""
    outputs, crossed, count_in, count_out = state
    img = frame.copy()
    low = dets[(dets[:, 4] > args.low_thresh) & (dets[:, 4] <= args.det_thresh)]
    vis.draw_detections(img, low, color=GRIS, show_score=False, dashed=True, thickness=max(1, vis.thickness // 2))
    vis.draw_tracks(img, outputs)
    for row in outputs:
        if int(row[4]) in crossed:  # destacar el cruce
            cx, cy = anchor_point(row)
            cv2.circle(img, (int(cx), int(cy)), 14, AMARILLO, -1)
    draw_counting_line(img, *line)
    img = vis.resize(img, scale)
    img[:70] = (img[:70] * 0.35).astype(img.dtype)      # franja oscura detrás del texto

    text = f"{title} | cruces: {count_in + count_out} (in: {count_in} | out: {count_out})"
    if gt is not None:
        text += f" | real (GT): {gt[0] + gt[1]} (in: {gt[0]} | out: {gt[1]})"
    Visualizer(font_scale=0.55).draw_text_lines(img, [text, f"tracks: {len(outputs)} | {info}"], color=BLANCO)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="archivo, carpeta de imágenes o índice de webcam")
    parser.add_argument("--classes", nargs="+", default=["person"], choices=list(COCO_CLASSES))
    parser.add_argument("--model", default="yolo11n.pt", help="pesos YOLO de Ultralytics (se descargan solos)")
    parser.add_argument("--conf", type=float, default=0.05, help="confianza mínima del detector")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--tracker", choices=["sort", "byte", "both"], default="both")
    parser.add_argument("--det-thresh", type=float, default=0.6, help="τ_high")
    parser.add_argument("--low-thresh", type=float, default=0.1, help="τ_low")
    parser.add_argument("--lost-seconds", type=float, default=1.0,
                        help="segundos que se mantiene un track perdido (1 s = 30 frames a 30 FPS)")
    parser.add_argument("--stride", type=int, default=1,
                        help="procesar 1 de cada N frames (p. ej. 2 para tratar un video de 60 FPS como 30)")
    parser.add_argument("--cmc", action="store_true", help="compensar movimiento de cámara")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--max-frames", type=int, default=None, help="máximo de frames del video a leer")
    parser.add_argument("--scale", type=float, default=0.6, help="escala de la ventana/video de salida")
    parser.add_argument("--review", action="store_true",
                        help="procesar todo primero y luego navegar con el teclado (no en vivo)")
    parser.add_argument("--save", default=None, help="guardar video de salida (.mp4)")
    parser.add_argument("--events", default=None, help="guardar CSV con cada cruce (para comparar con conteo manual)")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()

    # Carpetas de salida creadas de antemano: en un clon limpio no existe results/, y sin esto el CSV
    # de cruces fallaba al final del video y cv2.VideoWriter no guardaba nada (sin avisar)
    for out in (args.save, args.events):
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
    source = FrameSource(args.video)
    if args.review and source.is_webcam:
        sys.exit("--review necesita un video o una carpeta de imágenes (no una webcam)")
    effective_fps = source.fps / args.stride
    max_lost = max(1, round(args.lost_seconds * effective_fps))
    print(f"Video a {source.fps:.1f} FPS, procesando 1 de cada {args.stride} frames "
          f"({effective_fps:.1f} FPS efectivos); un track perdido se mantiene {max_lost} frames procesados")
    frames = iter(source)
    first = next(frames)
    h, w = first.shape[:2]
    if args.line:
        line = [(args.line[0], args.line[1]), (args.line[2], args.line[3])]
    elif args.no_window:
        line = [(0, h / 2), (w, h / 2)]
    else:
        line = pick_line(first, args.scale)
    # Para repetir exactamente el mismo conteo después (p. ej. en el informe) con --line
    (x1, y1), (x2, y2) = line
    print(f"Línea de conteo: --line {x1:.0f} {y1:.0f} {x2:.0f} {y2:.0f}")

    detector = YoloDetector(args.model, args.classes, args.conf, args.imgsz)
    names = ["sort", "byte"] if args.tracker == "both" else [args.tracker]
    trackers = {n: build_tracker(n, args.det_thresh, args.low_thresh, max_lost=max_lost) for n in names}
    counters = {n: LineCounter(*line) for n in names}
    titles = {n: n.upper() + (" + CMC" if args.cmc else "") for n in names}
    gt_seq = gt_sequence(args.video, args.classes)
    gt_counter = LineCounter(*line) if gt_seq is not None else None
    if gt_seq is not None:
        print(f"Secuencia con ground truth ({gt_seq.name}): se muestra también el conteo real")
    cmc = CameraMotionEstimator() if args.cmc else None
    panel_scale = args.scale if len(names) == 1 else args.scale / 1.4
    vis = Visualizer.for_display(panel_scale)   # cajas ~4 px y etiquetas legibles en pantalla
    events = []  # (tracker, frame, segundo, id, dirección)

    def process(k, frame):
        """Detector + trackers + contadores sobre el frame k. Devuelve el estado para dibujarlo."""
        dets = detector(frame)
        H = cmc.estimate(frame, dets[dets[:, 4] > 0.3, :4]) if cmc else None
        state = {"k": k, "dets": dets, "trackers": {}, "gt": None}
        for n in names:
            outputs = trackers[n].update(dets, H=H)
            n_before = len(counters[n].events)
            crossed = counters[n].update(outputs)
            for track_id, direction in counters[n].events[n_before:]:
                events.append((n, k + 1, round(k / source.fps, 2), track_id, direction))
            state["trackers"][n] = (outputs, crossed, counters[n].count_in, counters[n].count_out)
        if gt_counter is not None:
            g = gt_seq.gt(k + 1).copy()                            # frames MOT desde 1
            # el GT anota el cuerpo completo aunque salga de la imagen (pies bajo el borde); se
            # recorta a la imagen, como las cajas del detector, para que el pie pise la misma línea
            g[:, [0, 2]] = g[:, [0, 2]].clip(0, w)
            g[:, [1, 3]] = g[:, [1, 3]].clip(0, h)
            gt_counter.update(np.column_stack([g[:, :5], np.ones(len(g))]))
            state["gt"] = (gt_counter.count_in, gt_counter.count_out)
        return state

    def render(frame, state, info, status=None):
        panels = [draw_panel(vis, frame, titles[n], state["trackers"][n], state["dets"], line, args,
                             panel_scale, state["gt"], info) for n in names]
        if len(panels) == 2:   # separador entre SORT y BYTE
            panels.insert(1, np.zeros((panels[0].shape[0], 6, 3), np.uint8))
        img = np.hstack(panels)
        if status:
            Visualizer(font_scale=0.55).draw_text_lines(img, [status], origin=(15, img.shape[0] - 15))
        return img

    def all_frames():
        yield first
        yield from frames

    writer = None
    states = []          # solo en --review
    paused = False
    t_start = t_prev = time.perf_counter()
    fps = 0.0
    for k, frame in enumerate(all_frames()):
        if args.max_frames and k >= args.max_frames:
            break
        if k % args.stride:
            continue
        state = process(k, frame)
        now = time.perf_counter()
        instant = 1.0 / max(now - t_prev, 1e-6)
        fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant   # promedio móvil (más estable)
        t_prev = now

        if args.review:
            states.append(state)
            if len(states) % 25 == 0:
                print(f"  procesados {len(states)} frames ({fps:.1f} FPS)")
        need_img = args.save or (not args.review and not args.no_window)
        img = render(frame, state, f"{fps:.1f} FPS") if need_img else None
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), effective_fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        if not args.review and not args.no_window:
            key = vis.show(img, WINDOW, delay=0 if paused else 1)
            if key == ord(" "):
                paused = not paused
            elif key in (ord("q"), 27):
                break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    n_processed = len(states) if args.review else None
    elapsed = time.perf_counter() - t_start
    print(f"Procesado en {elapsed:.1f} s (detector + trackers{' + dibujo' if not args.review else ''})"
          + (f": {n_processed} frames, {n_processed / max(elapsed, 1e-6):.1f} FPS" if n_processed else ""))
    for n in names:
        c = counters[n]
        print(f"{n.upper()}: {c.total} cruces (in: {c.count_in} | out: {c.count_out}), "
              f"{trackers[n]._next_id - 1} ids creados")
    if gt_counter is not None:
        print(f"Real (GT): {gt_counter.total} cruces (in: {gt_counter.count_in} | out: {gt_counter.count_out})")
    if args.events:
        with open(args.events, "w", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow(["tracker", "frame", "segundo", "id", "direccion"])
            writer_csv.writerows(events)
        print(f"Cruces guardados en {args.events}")

    if args.review and states and not args.no_window:
        def review_image(i, status=None):
            st = states[i]
            return render(source.read(st["k"]), st, f"frame {st['k'] + 1}", status)
        play(review_image, len(states), WINDOW_REVIEW, delay=round(1000 / effective_fps))


if __name__ == "__main__":
    main()
