"""Herramienta gráfica para verificar la asociación húngara (sugerencia del tutor).

Dibujo:
    - par asociado: track (continuo) y detección (punteada) del MISMO color, unidos por una línea
    - track sin detección: gris
    - detección sin track (candidata a track nuevo): roja punteada

Modos:
    synthetic (por defecto): los casos de los tests en un mosaico 2x2
        (5 con 5 desordenadas, una detección desaparece, detecciones que no calzan,
         caso donde greedy falla y el húngaro acierta)
    mot17: frame real; los "tracks" son las cajas del GT en el frame t y las detecciones son
           las del detector en el frame t + gap (mientras mayor el gap, más difícil asociar)
    tracker: el húngaro DENTRO del tracker real, frame a frame (con movimiento). Corre SORT o BYTE
           sobre una secuencia y dibuja, en cada frame, las cajas PREDICHAS por el Kalman
           (continuas), las detecciones (punteadas) y los pares de cada asociación: la 1ª con las
           detecciones altas y, en BYTE, la 2ª con las bajas (etiqueta "2a"). Se navega con el
           teclado como la demo del Kalman (espacio, flechas izquierda / derecha, q).

Uso (desde la raíz del repo):
    python scripts/plot_matching_example.py
    python scripts/plot_matching_example.py --mode mot17 --seq MOT17-04 --frame 100 --gap 5
    python scripts/plot_matching_example.py --mode tracker                      # BYTE en MOT17-09
    python scripts/plot_matching_example.py --mode tracker --tracker sort --seq MOT17-04 --start 300
    python scripts/plot_matching_example.py --save matching.png --no-window
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import build_tracker  # noqa: E402
from src.tracker.matching import HungarianMatcher, iou_matrix  # noqa: E402
from src.tracker.track import TrackState  # noqa: E402
from src.utils.player import play  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.visualization import BLANCO, GRIS, ROJO, Visualizer, blank_canvas  # noqa: E402

NARANJO = (0, 140, 255)
WINDOW_TRACKER = "Hungaro dentro del tracker (espacio: pausa, flechas: frame a frame, q: salir)"


def row_of_boxes(n, x0=60, y0=120, w=60, h=150, gap=140):
    return np.array([[x0 + i * gap, y0, x0 + i * gap + w, y0 + h] for i in range(n)], float)


def synthetic_cases():
    """(título, cajas de tracks, cajas de detecciones)."""
    rng = np.random.default_rng(0)
    tracks = row_of_boxes(5)
    order = np.array([3, 0, 4, 1, 2])
    cases = [
        ("Caso 1: 5 tracks con 5 detecciones desordenadas",
         tracks, tracks[order] + rng.normal(0, 6, (5, 4))),
        ("Caso 2: una deteccion desaparece",
         tracks, np.delete(tracks, 2, axis=0) + rng.normal(0, 6, (4, 4))),
        ("Caso 3: detecciones que no calzan",
         tracks[:3], row_of_boxes(3, x0=440, y0=200, gap=100)),
    ]
    # Caso 4: greedy vs húngaro. IoU: A-d0 = 0.66, A-d1 = 0.36, B-d0 = 0.31, B-d1 = 0.
    # Greedy toma primero A-d0 (el mayor) y B queda sin pareja válida.
    # El húngaro elige A-d1 + B-d0 (costo 0.64 + 0.69 = 1.33 < 0.34 + 1e6, porque B-d1 es inválido) y asocia ambos.
    a, b = [300, 100, 380, 280], [255, 140, 335, 320]
    d0, d1 = [294, 125, 374, 305], [337, 96, 417, 276]
    cases.append(("Caso 4: greedy dejaria a T1 sin pareja; el hungaro asocia ambos",
                  np.array([a, b], float), np.array([d0, d1], float)))
    return cases


def draw_case(vis, img, title, track_boxes, det_boxes, matcher, show_iou=True):
    matches, unmatched_t, unmatched_d = matcher.match(track_boxes, det_boxes)
    ious = iou_matrix(track_boxes, det_boxes) if show_iou else None
    vis.draw_matches(img, track_boxes, det_boxes, matches, unmatched_t, unmatched_d, ious)
    vis.draw_text_lines(img, [title, f"{len(matches)} pares | {len(unmatched_t)} tracks sin det. | "
                                     f"{len(unmatched_d)} det. sin track"])
    return img


# ------------------------------------------------------------ modo tracker
def record_tracker(seq, kind, source, start, n_frames):
    """Corre el tracker desde el frame 1 (así los tracks ya existen al llegar a `start`) y guarda,
    para cada frame a mostrar, sus detecciones y lo que pasó en cada asociación."""
    tracker = build_tracker(kind)
    last = min(seq.num_frames, start + n_frames - 1)
    records = []
    for frame in range(1, last + 1):
        dets = seq.detections(frame, source=source)
        tracker.update(dets)
        if frame >= start:
            records.append({"frame": frame, "dets": dets, "assoc": tracker.last_associations})
    return tracker, records


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def draw_tracker_frame(seq, rec, tracker, kind, vis, scale, status=None):
    """Una imagen: predicciones, detecciones y pares de cada asociación del frame rec["frame"]."""
    img = seq.image(rec["frame"])
    dets = rec["dets"]
    high, low_thr, new_thr = tracker.det_thresh, getattr(tracker, "low_thresh", 0.1), tracker.new_track_thresh
    first = rec["assoc"][0]
    second = rec["assoc"][1] if len(rec["assoc"]) > 1 else None

    # Detecciones bajas (D_low) en gris fino: SORT las ignora; BYTE solo usa las que asocia (2ª)
    for d in dets[(dets[:, 4] > low_thr) & (dets[:, 4] <= high)]:
        vis.draw_box(img, d, GRIS, dashed=True, thickness=max(1, vis.thickness // 2))

    def draw_pair(track_box, det, track_id, label):
        color = vis.color_for_id(track_id)
        vis.draw_box(img, track_box, color, label=label)          # predicción del Kalman
        vis.draw_box(img, det, color, dashed=True)                # detección asociada
        vis.draw_line(img, center(track_box), center(det), color, 2)

    matched = set()
    for i, j in first["matches"]:                                 # 1ª asociación (D_high)
        track_id = first["track_ids"][i]
        matched.add(track_id)
        draw_pair(first["track_boxes"][i], first["detections"][j], track_id, f"id {track_id}")
    n_second = 0
    if second is not None:                                        # 2ª asociación (D_low, BYTE)
        for i, j in second["matches"]:
            track_id, d = second["track_ids"][i], second["detections"][j]
            matched.add(track_id)
            n_second += 1
            draw_pair(second["track_boxes"][i], d, track_id, f"id {track_id} 2a ({d[4]:.2f})")

    # Tracks sin detección en ninguna asociación (el estado es el del frame anterior)
    fate = {TrackState.TRACKED: "pasa a perdido", TrackState.LOST: "perdido",
            TrackState.NEW: "nuevo: se elimina"}
    unmatched = [(b, t, st) for b, t, st in zip(first["track_boxes"], first["track_ids"], first["track_states"])
                 if t not in matched]
    for box, track_id, state in unmatched:
        vis.draw_box(img, box, GRIS, label=f"id {track_id} sin det. ({fate[state]})")

    # Detecciones altas sin track: crean un track nuevo solo si score >= new_track_thresh
    n_new = 0
    for j in first["unmatched_dets"]:
        d = first["detections"][j]
        if d[4] >= new_thr:
            n_new += 1
            vis.draw_box(img, d, ROJO, label=f"nueva {d[4]:.2f}", dashed=True)
        else:
            vis.draw_box(img, d, NARANJO, label=f"sin track {d[4]:.2f}", dashed=True)

    img = vis.resize(img, scale)
    summary = f"1a asociacion (score > {high}): {len(first['matches'])} pares"
    if second is not None:
        summary += f" | 2a ({low_thr}-{high}): {n_second} pares"
    summary += f" | sin det.: {len(unmatched)} | nuevas: {n_new}"
    low_text = "no usada" if second is not None else "ignorada"
    lines = [f"{seq.name} frame {rec['frame']} | {kind.upper()} | continua: prediccion Kalman, punteada: deteccion",
             summary,
             f"gris: track sin det. | rojo: nueva | naranjo: alta sin track (< {new_thr:.1f}) | gris fino: baja {low_text}"]
    if status:
        lines.append(status)
    band = 16 + 32 * len(lines)                       # franja oscura detrás del texto (legibilidad)
    img[:band] = (img[:band] * 0.35).astype(img.dtype)
    Visualizer(font_scale=0.6).draw_text_lines(img, lines, color=BLANCO)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["synthetic", "mot17", "tracker"], default="synthetic")
    parser.add_argument("--seq", default=None, help="secuencia (por defecto MOT17-04; en modo tracker MOT17-09)")
    parser.add_argument("--source", default="yolox_ablation", help="detector: yolox_ablation, frcnn, sdp, dpm")
    parser.add_argument("--frame", type=int, default=100)
    parser.add_argument("--gap", type=int, default=1, help="frames entre los tracks (GT) y las detecciones")
    parser.add_argument("--min-score", type=float, default=0.6)
    parser.add_argument("--iou", type=float, default=0.2, help="umbral de IoU del húngaro")
    parser.add_argument("--show-iou", action="store_true", help="mostrar el IoU de cada par en modo mot17")
    parser.add_argument("--tracker", choices=["sort", "byte"], default="byte", help="modo tracker")
    parser.add_argument("--start", type=int, default=1, help="modo tracker: primer frame a mostrar")
    parser.add_argument("--frames", type=int, default=300, help="modo tracker: cantidad de frames")
    parser.add_argument("--delay", type=int, default=50, help="modo tracker: ms entre frames al reproducir")
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--save", default=None, help="guardar imagen (.png); en modo tracker, video (.mp4)")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()

    vis = Visualizer()
    matcher = HungarianMatcher(args.iou)

    if args.mode == "tracker":
        seq = MOTSequence(REPO_ROOT / "data" / "MOT17" / "secuencias" / (args.seq or "MOT17-09"))
        tracker, records = record_tracker(seq, args.tracker, args.source, args.start, args.frames)
        if not records:
            sys.exit(f"--start {args.start} está fuera de la secuencia ({seq.num_frames} frames)")
        scale = args.scale or 0.6
        big = Visualizer.for_display(scale)  # se dibuja a tamaño completo y luego se reduce

        def frame_image(k, status=None):
            return draw_tracker_frame(seq, records[k], tracker, args.tracker, big, scale, status)

        if args.save:
            first = frame_image(0)
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), seq.info["frame_rate"],
                                     (first.shape[1], first.shape[0]))
            for k in range(len(records)):
                writer.write(first if k == 0 else frame_image(k))
            writer.release()
            print(f"Video guardado en {args.save}")
        if not args.no_window:
            play(frame_image, len(records), WINDOW_TRACKER, args.delay)
        return

    if args.mode == "synthetic":
        panels = []
        for title, t_boxes, d_boxes in synthetic_cases():
            panels.append(draw_case(vis, blank_canvas(760, 420), title, t_boxes, d_boxes, matcher))
        img = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        scale = args.scale or 1.0
    else:
        seq = MOTSequence(REPO_ROOT / "data" / "MOT17" / "secuencias" / (args.seq or "MOT17-04"))
        tracks = seq.gt(args.frame)[:, :4]
        dets = seq.detections(args.frame + args.gap, source=args.source, min_score=args.min_score)[:, :4]
        img = seq.image(args.frame + args.gap)
        title = (f"{seq.name}: GT frame {args.frame} vs {args.source} frame {args.frame + args.gap} "
                 f"(score >= {args.min_score}, IoU >= {args.iou})")
        draw_case(vis, img, title, tracks, dets, matcher, show_iou=args.show_iou)
        scale = args.scale or 0.6

    img = vis.resize(img, scale)
    if args.save:
        vis.save(img, args.save)
        print(f"Guardado en {args.save}")
    if not args.no_window:
        vis.show(img, "Asociacion hungara (tecla para cerrar)")


if __name__ == "__main__":
    main()
