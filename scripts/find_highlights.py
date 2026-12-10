"""Busca y exporta frames donde se VE una mejora, para la presentación y el informe.

Partes (--part):
    byte  BYTE vs SORT: en cada secuencia, el frame donde BYTE cubre más personas del GT que SORT.
          Imagen: SORT | BYTE lado a lado; en amarillo punteado, las personas que solo BYTE sigue
          (casi siempre parcialmente tapadas: su detección tiene score bajo y SORT la descarta).
    cmc   BYTE vs BYTE + CMC (secuencias con cámara en movimiento): cambios de identidad de BYTE
          que NO ocurren con CMC. Imagen: la misma persona en los mismos frames, arriba sin CMC (el
          id cambia) y abajo con CMC (el id se mantiene).
    app   BYTE vs BYTE + apariencia: lo mismo que cmc, en todas las secuencias.
    video frames elegidos de un video de salida de track_video.py (--save), p. ej. para los casos
          de falla del video propio (--panel sort|byte|both, --frames del video original).

Usa los resultados ya calculados (mitad de validación):
    byte: results/sort y results/byte (run_tracker.py)
    cmc / app: results/experimentos/yolox_ablation/componentes/{byte,byte_cmc,byte_app} (experiments.py)
Un cambio de identidad se detecta contra el GT con src/failure_analysis.py (igual que failure_cases.py).

Uso (desde la raíz del repo):
    uv run python scripts/find_highlights.py --part byte
    uv run python scripts/find_highlights.py --part cmc --per-seq 3
    uv run python scripts/find_highlights.py --part app
    uv run python scripts/find_highlights.py --part video --demo results/video_propio/entrada_die_01_demo.mp4 \
        --panel byte --frames 620 660 690 740        # el id 1 pasa del que sale al que entra
    uv run python scripts/find_highlights.py --part video --demo results/video_propio/entrada_die_01_demo.mp4 \
        --panel both --frames 979                    # la persona tapada: BYTE la sigue, SORT no
Salida: results/figuras/<part>/*.png y un resumen en pantalla.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.failure_analysis import find_id_switches, results_to_frame_dict  # noqa: E402
from src.pipeline import ALL_SEQS, MOVING_CAMERA, SEQ_ROOT  # noqa: E402
from src.tracker.matching import iou_matrix  # noqa: E402
from src.utils.mot_io import read_mot_file  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import half_val_frames  # noqa: E402
from src.utils.visualization import AMARILLO, BLANCO, VERDE, Visualizer  # noqa: E402

COMPONENTS = REPO_ROOT / "results" / "experimentos" / "yolox_ablation" / "componentes"
OUT_ROOT = REPO_ROOT / "results" / "figuras"


# ------------------------------------------------------------------ datos
def load_seq(name):
    """Secuencia, offset (frame real = frame de resultados + offset) y GT de la mitad de validación,
    renumerado igual que los resultados: {frame: (N, 6) [x1, y1, x2, y2, gt_id, visibilidad]}."""
    seq = MOTSequence(SEQ_ROOT / name)
    frames = half_val_frames(seq.num_frames)
    offset = frames[0] - 1
    gt = {f - offset: seq.gt(f) for f in frames if len(seq.gt(f))}
    return seq, offset, gt


def load_tracks(results_dir, name):
    return results_to_frame_dict(read_mot_file(Path(results_dir) / "data" / f"{name}.txt"))


def matched_track(tracks_f, box, thr=0.5):
    """Id del track con mayor IoU (>= thr) con la caja `box` del GT, o None."""
    if tracks_f is None or len(tracks_f) == 0:
        return None
    iou = iou_matrix(np.asarray(box)[None, :4], tracks_f[:, :4])[0]
    j = int(iou.argmax())
    return int(tracks_f[j, 4]) if iou[j] >= thr else None


def gt_box(gt, frame, gt_id):
    rows = gt.get(frame, np.empty((0, 6)))
    rows = rows[rows[:, 4] == gt_id]
    return rows[0, :4] if len(rows) else None


# ------------------------------------------------------------------ dibujo
def crop_around(img, boxes, margin=0.8, size=(320, 420)):
    """Recorte alrededor de las cajas, con margen y de al menos `size` píxeles originales (así una
    persona pequeña no se amplía tanto que las etiquetas se tapen)."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
    x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w = max((x2 - x1) * (1 + 2 * margin), size[0]) / 2
    half_h = max((y2 - y1) * (1 + margin), size[1]) / 2
    x1, x2 = int(max(cx - half_w, 0)), int(min(cx + half_w, img.shape[1]))
    y1, y2 = int(max(cy - half_h, 0)), int(min(cy + half_h, img.shape[0]))
    return cv2.resize(img[y1:y2, x1:x2], size)


def title_bar(width, text, height=40):
    bar = np.full((height, width, 3), 30, np.uint8)
    Visualizer(font_scale=0.6).draw_text_lines(bar, [text], origin=(10, 27))
    return bar


def person_row(seq, offset, gt, tracks, gt_id, frames, label, vis):
    """Una fila: la persona gt_id en cada frame, con los tracks que la cubren (caja gruesa + id)."""
    boxes = [b for b in (gt_box(gt, f, gt_id) for f in frames) if b is not None]
    panels = []
    for f in frames:
        img = seq.image(f + offset)
        box = gt_box(gt, f, gt_id)
        trk = tracks.get(f, np.empty((0, 6)))
        if box is not None and len(trk):
            near = iou_matrix(box[None], trk[:, :4])[0] >= 0.3        # tracks sobre esa persona
            vis.draw_tracks(img, trk[near])
            vis.draw_box(img, box, VERDE, dashed=True, thickness=max(1, vis.thickness // 2))
        panel = crop_around(img, boxes)
        Visualizer(font_scale=0.55).draw_text_lines(panel, [f"frame {f + offset}"], origin=(8, 22))
        panels.append(panel)
    row = np.hstack(panels)
    return np.vstack([title_bar(row.shape[1], label), row])


# ------------------------------------------------------------------ partes
def part_byte(args):
    out_dir = OUT_ROOT / "byte"
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = 0.5
    vis = Visualizer.for_display(scale)
    for name in args.seqs:
        seq, offset, gt = load_seq(name)
        sort, byte = load_tracks(REPO_ROOT / "results" / "sort", name), load_tracks(REPO_ROOT / "results" / "byte", name)
        best, best_gain = None, -1
        for f, rows in gt.items():
            rows = rows[rows[:, 5] >= 0.1]                              # personas al menos algo visibles
            cov_s = [matched_track(sort.get(f), r[:4]) is not None for r in rows]
            cov_b = [matched_track(byte.get(f), r[:4]) is not None for r in rows]
            gain = sum(b and not s for s, b in zip(cov_s, cov_b))
            if gain > best_gain:
                best, best_gain = (f, rows, cov_s, cov_b), gain
        f, rows, cov_s, cov_b = best
        panels = []
        for label, tracks, cov in (("SORT", sort, cov_s), ("BYTE", byte, cov_b)):
            img = seq.image(f + offset)
            vis.draw_tracks(img, tracks.get(f, np.empty((0, 6))))
            if label == "BYTE":                                         # las que solo BYTE sigue
                for r, s, b in zip(rows, cov_s, cov_b):
                    if b and not s:
                        vis.draw_box(img, r, AMARILLO, dashed=True)
            img = vis.resize(img, scale)
            n = sum(cov)
            note = f" | amarillo: {best_gain} que solo BYTE sigue" if label == "BYTE" else ""
            img[:40] = (img[:40] * 0.35).astype(img.dtype)
            Visualizer(font_scale=0.6).draw_text_lines(
                img, [f"{name} frame {f + offset} | {label}: {n} de {len(rows)} personas del GT{note}"],
                color=BLANCO)
            panels.append(img)
        sheet = np.hstack([panels[0], np.zeros((panels[0].shape[0], 6, 3), np.uint8), panels[1]])
        path = out_dir / f"{name}_frame{f + offset}.png"
        cv2.imwrite(str(path), sheet)
        print(f"{name}: frame {f + offset}, BYTE sigue a {best_gain} personas más que SORT -> {path.name}")


def part_fixed(args, improved, label_improved):
    """Cambios de identidad de BYTE que desaparecen con la mejora (CMC o apariencia)."""
    out_dir = OUT_ROOT / args.part
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = Visualizer(thickness=5, font_scale=1.0)   # los recortes se amplían: cajas no tan gruesas
    total_base = total_fixed = 0
    for name in args.seqs:
        seq, offset, gt = load_seq(name)
        base, better = load_tracks(COMPONENTS / "byte", name), load_tracks(COMPONENTS / improved, name)
        sw_base, sw_better = find_id_switches(gt, base), find_id_switches(gt, better)
        fixed = []
        for sw in sw_base:
            near = [s for s in sw_better if s.gt_id == sw.gt_id and abs(s.frame - sw.frame) <= 10]
            box_old, box_new = gt_box(gt, sw.last_frame_old, sw.gt_id), gt_box(gt, sw.frame, sw.gt_id)
            if near or box_old is None or box_new is None:
                continue
            id_old = matched_track(better.get(sw.last_frame_old), box_old)
            id_new = matched_track(better.get(sw.frame), box_new)
            if id_old is not None and id_old == id_new:               # con la mejora mantiene el id
                fixed.append((sw, id_old))
        total_base += len(sw_base)
        total_fixed += len(fixed)
        # primero las personas más grandes (se ven mejor en una slide)
        fixed.sort(key=lambda c: -(gt_box(gt, c[0].frame, c[0].gt_id)[3] - gt_box(gt, c[0].frame, c[0].gt_id)[1]))
        print(f"{name}: {len(sw_base)} cambios de identidad en BYTE; {len(fixed)} no ocurren con {label_improved}")
        for k, (sw, kept_id) in enumerate(fixed[: args.per_seq]):
            frames = [sw.last_frame_old, sw.frame]
            if sw.gap > 0:
                frames.insert(1, sw.last_frame_old + (sw.gap + 1) // 2)
            top = person_row(seq, offset, gt, base, sw.gt_id, frames,
                             f"BYTE: id {sw.old_track_id} -> id {sw.new_track_id} (cambio de identidad)", vis)
            bottom = person_row(seq, offset, gt, better, sw.gt_id, frames,
                                f"BYTE + {label_improved}: id {kept_id} se mantiene", vis)
            sheet = np.vstack([title_bar(top.shape[1], f"{name} | persona GT {sw.gt_id} | verde punteado: GT"),
                               top, np.zeros((6, top.shape[1], 3), np.uint8), bottom])
            path = out_dir / f"{name}_caso{k + 1}_frame{sw.frame + offset}.png"
            cv2.imwrite(str(path), sheet)
    print(f"\nTotal: {total_fixed} de {total_base} cambios de identidad de BYTE no ocurren con {label_improved}"
          f" (pueden aparecer otros nuevos; el balance neto está en experiments.py --exp componentes)")


def part_video(args):
    """Frames elegidos de un video de salida de track_video.py (SORT | BYTE lado a lado)."""
    out_dir = OUT_ROOT / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.demo))
    panels = []
    for k in args.frames:                                  # k: frame del video ORIGINAL
        cap.set(cv2.CAP_PROP_POS_FRAMES, k // args.stride)
        ok, img = cap.read()
        if not ok:
            sys.exit(f"No se pudo leer el frame {k} de {args.demo}")
        w = img.shape[1]
        img = {"sort": img[:, : w // 2 - 3], "byte": img[:, w // 2 + 3:], "both": img}[args.panel]
        Visualizer(font_scale=0.8).draw_text_lines(img, [f"frame {k}"], origin=(12, img.shape[0] - 18))
        panels.append(img)
    sheet = np.vstack(panels) if args.panel == "both" else np.hstack(panels)
    path = out_dir / f"{Path(args.demo).stem}_{args.panel}_{'-'.join(map(str, args.frames))}.png"
    cv2.imwrite(str(path), sheet)
    print(f"Guardado {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["byte", "cmc", "app", "video"], required=True)
    parser.add_argument("--demo", default=None, help="video: salida de track_video.py --save")
    parser.add_argument("--frames", nargs="+", type=int, default=None, help="video: frames del video original")
    parser.add_argument("--panel", choices=["sort", "byte", "both"], default="both", help="video: qué panel")
    parser.add_argument("--stride", type=int, default=2, help="video: el --stride usado en track_video.py")
    parser.add_argument("--seqs", nargs="+", default=None, help="por defecto: todas (cmc: solo cámara móvil)")
    parser.add_argument("--per-seq", type=int, default=2, help="cmc/app: imágenes por secuencia")
    args = parser.parse_args()
    if args.seqs is None:
        args.seqs = MOVING_CAMERA if args.part == "cmc" else ALL_SEQS
    if args.part == "video":
        if not args.demo or not args.frames:
            sys.exit("--part video necesita --demo y --frames")
        part_video(args)
        return
    if args.part == "byte":
        part_byte(args)
    elif args.part == "cmc":
        part_fixed(args, "byte_cmc", "CMC")
    else:
        part_fixed(args, "byte_app", "apariencia")
    print(f"Imágenes en {OUT_ROOT / args.part}")


if __name__ == "__main__":
    main()
