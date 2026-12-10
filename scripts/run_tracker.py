"""Corre SORT y/o BYTE sobre secuencias de MOT17: guarda resultados (formato MOTChallenge) y/o
muestra el video con las identidades. Opcional: CMC (--cmc) y apariencia (--appearance).

Visualización (--show / --save-video):
    - cada track con un color fijo por id (la caja es la del Kalman corregido)
    - --show-low: detecciones bajas (τ_low < score <= τ_high) punteadas, con su score:
        blancas = las que BYTE usó en su 2ª asociación; grises = descartadas (en SORT son todas
        grises: SORT ignora las detecciones bajas)
    - --tracker both: SORT y BYTE lado a lado sobre las MISMAS detecciones. Los números de id NO
      se corresponden entre paneles: cada tracker numera en el orden en que crea sus tracks.
    - el tracking se calcula completo antes de mostrar, así se puede navegar con el teclado
      (src/utils/player.py): espacio reproducir / pausar, flechas izquierda / derecha (o A / D)
      frame a frame, q / ESC salir. --start elige el primer frame a mostrar.

Uso (desde la raíz del repo):
    uv run python scripts/run_tracker.py --seqs MOT17-02 --tracker both --show --show-low
    uv run python scripts/run_tracker.py --seqs MOT17-02 --tracker both --show --show-low --start 300
    uv run python scripts/run_tracker.py --seqs MOT17-10 --tracker byte --split val_half --cmc --show
    uv run python scripts/run_tracker.py --seqs all --tracker byte --source yolox_ablation \
        --split val_half --out results/byte
(--source es yolox_ablation por defecto; se escribe explícito en los comandos de resultados.)

Salida: <out>/data/<SEQ>.txt con líneas  frame,id,x,y,w,h,score,-1,-1,-1
(con --split val_half los frames se renumeran desde 1, igual que el GT de half-val).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (ALL_SEQS, SEQ_ROOT, build_tracker, get_embeddings,  # noqa: E402
                          get_homographies, track_sequence, write_mot_results)
from src.utils.player import play  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import frames_for_split  # noqa: E402
from src.utils.visualization import BLANCO, GRIS, Visualizer  # noqa: E402

WINDOW = "Tracking (espacio: pausa, flechas: frame a frame, q: salir)"


def run_one(seq, kind, args, homographies, embeddings):
    """Corre un tracker sobre la secuencia. Devuelve (filas para el archivo de resultados,
    {frame: (salida (K,6), detecciones bajas usadas o None)}, segundos de tracking)."""
    tracker = build_tracker(kind, args.det_thresh, args.low_thresh, args.iou, args.max_lost,
                            args.appearance, args.app_weight, args.app_thresh)
    per_frame = {}

    def record(frame, dets, outputs):
        used = getattr(tracker, "last_used_low", None)          # solo BYTE lo tiene
        per_frame[frame] = (outputs.copy(), None if used is None else used.copy())

    t0 = time.perf_counter()
    # Se cargan las detecciones con score >= τ_low también para SORT: SORT igual ignora las de
    # score <= τ_high (el resultado es idéntico) y así ambos trackers ven las mismas detecciones.
    rows = track_sequence(seq, tracker, args.source, args.split, args.max_frames, args.low_thresh,
                          homographies, embeddings, record)
    return rows, per_frame, time.perf_counter() - t0


def tag(kind, args):
    return kind.upper() + (" + CMC" if args.cmc else "") + (" + apariencia" if args.appearance else "")


def draw_panel(img, seq, frame, kind, outputs, used_low, low, args, vis, scale):
    """Un panel: tracks (+ detecciones bajas) dibujados a tamaño completo; el texto se escribe
    después de reducir la imagen para que sea legible."""
    panel = img.copy()
    if args.show_low:
        thin = max(1, vis.thickness // 2)                      # las bajas, más finas que los tracks
        vis.draw_detections(panel, low, color=GRIS, show_score=True, dashed=True, thickness=thin)
        if used_low is not None and len(used_low):
            vis.draw_detections(panel, used_low, color=BLANCO, show_score=True, dashed=True, thickness=thin)
    vis.draw_tracks(panel, outputs)
    panel = vis.resize(panel, scale)
    panel[:70] = (panel[:70] * 0.35).astype(panel.dtype)   # franja oscura detrás del texto

    info = f"tracks reportados: {len(outputs)}"
    if args.show_low:
        info += (f" | bajas usadas: {len(used_low)} de {len(low)}" if used_low is not None
                 else f" | bajas: {len(low)} ignoradas")
    Visualizer(font_scale=0.55).draw_text_lines(
        panel, [f"{seq.name} | {tag(kind, args)} | {args.source} | frame {frame}", info])
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seqs", nargs="+", default=["MOT17-04"], help="secuencias o 'all'")
    parser.add_argument("--tracker", choices=["sort", "byte", "both"], default="byte",
                        help="both: SORT y BYTE lado a lado (solo para ver; no se puede usar con --out)")
    parser.add_argument("--source", default="yolox_ablation",
                        help="detector: yolox_ablation (protocolo principal), frcnn, sdp, dpm; "
                             "yolox solo existe en MOT17-04 y tiene fuga de datos")
    parser.add_argument("--split", choices=["full", "val_half", "train_half"], default="full")
    parser.add_argument("--det-thresh", type=float, default=0.6, help="τ_high")
    parser.add_argument("--low-thresh", type=float, default=0.1, help="τ_low (solo BYTE)")
    parser.add_argument("--iou", type=float, default=0.2, help="IoU mínimo para asociar")
    parser.add_argument("--max-lost", type=int, default=30)
    parser.add_argument("--cmc", action="store_true", help="compensar movimiento de cámara")
    parser.add_argument("--appearance", action="store_true", help="usar embeddings ResNet en la 1ª asociación")
    parser.add_argument("--app-weight", type=float, default=0.5, help="peso del IoU vs apariencia")
    parser.add_argument("--app-thresh", type=float, default=None, help="distancia coseno máxima")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", default=None, help="carpeta de resultados (se crea <out>/data/)")
    parser.add_argument("--show", action="store_true", help="ventana con navegación por teclado")
    parser.add_argument("--show-low", action="store_true", help="dibujar las detecciones bajas (D_low)")
    parser.add_argument("--start", type=int, default=None,
                        help="primer frame (número real de la secuencia) a mostrar")
    parser.add_argument("--delay", type=int, default=33, help="ms entre frames al reproducir")
    parser.add_argument("--save-video", default=None)
    parser.add_argument("--scale", type=float, default=None,
                        help="escala de la ventana (por defecto 0.6; 0.45 con --tracker both)")
    args = parser.parse_args()
    if args.tracker == "both" and args.out:
        sys.exit("--out guarda resultados de un solo tracker: usa --tracker sort o --tracker byte")

    kinds = ["sort", "byte"] if args.tracker == "both" else [args.tracker]
    scale = args.scale or (0.45 if len(kinds) == 2 else 0.6)
    # se dibuja a tamaño completo; for_display compensa la reducción: cajas ~4 px en pantalla
    vis = Visualizer.for_display(scale)

    for name in (ALL_SEQS if args.seqs == ["all"] else args.seqs):
        seq = MOTSequence(SEQ_ROOT / name)
        frames = frames_for_split(seq.num_frames, args.split)
        if args.max_frames:
            frames = frames[: args.max_frames]
        homographies = get_homographies(seq, frames, args.source) if args.cmc else None
        embeddings = get_embeddings(seq, frames, args.source, args.low_thresh) if args.appearance else None

        results = {}
        for kind in kinds:
            rows, per_frame, elapsed = run_one(seq, kind, args, homographies, embeddings)
            results[kind] = per_frame
            print(f"{seq.name} | {tag(kind, args)}: {len(frames)} frames, {len(rows)} cajas, "
                  f"{len(frames) / elapsed:.0f} FPS (solo tracking)")
            if args.out:
                write_mot_results(rows, Path(args.out) / "data" / f"{name}.txt")

        if not (args.show or args.save_video):
            continue
        shown = [f for f in sorted(results[kinds[0]]) if args.start is None or f >= args.start]
        if not shown:
            sys.exit(f"--start {args.start} queda fuera de los frames del split ({frames[0]}-{frames[-1]})")

        def render(k, status=None):
            frame = shown[k]
            img = seq.image(frame)
            dets = seq.detections(frame, source=args.source)
            low = dets[(dets[:, 4] > args.low_thresh) & (dets[:, 4] <= args.det_thresh)]
            panels = [draw_panel(img, seq, frame, kind, *results[kind][frame], low, args, vis, scale)
                      for kind in kinds]
            if len(panels) == 2:   # separador entre SORT y BYTE
                panels.insert(1, np.zeros((panels[0].shape[0], 6, 3), np.uint8))
            out = np.hstack(panels)
            if status:
                Visualizer(font_scale=0.55).draw_text_lines(out, [status], origin=(15, out.shape[0] - 15))
            return out

        if args.save_video:
            first = render(0)
            writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), seq.info["frame_rate"],
                                     (first.shape[1], first.shape[0]))
            for k in range(len(shown)):
                writer.write(first if k == 0 else render(k))
            writer.release()
            print(f"Video guardado en {args.save_video}")
        if args.show:
            play(render, len(shown), WINDOW, args.delay)

    if args.out:
        print(f"Resultados en {Path(args.out) / 'data'}")


if __name__ == "__main__":
    main()
