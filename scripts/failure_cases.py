"""Casos de falla: encuentra los cambios de identidad de un tracker y guarda imágenes de cada uno.

Para cada cambio de identidad (ver src/failure_analysis.py) se guarda una imagen con 3 recortes:
el último frame con el id viejo, un frame intermedio (si hubo hueco) y el frame con el id nuevo.
La persona del GT se marca en verde punteado; los tracks, con su color de id.
Además se clasifica cada cambio según:
    - hueco: directo (0 frames) vs tras perder a la persona (oclusión / falta de detección)
    - visibilidad mínima de la persona en el GT entre el último frame con el id viejo y el
      cambio (MOT17 la anota de 0 a 1; < 0.5 indica oclusión fuerte)

Uso (requiere resultados de run_tracker.py con --split val_half):
    uv run python scripts/failure_cases.py --results results/byte --seqs MOT17-02 MOT17-10
Salida: <results>/casos_falla/{resumen.csv, <SEQ>_caso<k>.png}
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.failure_analysis import find_id_switches, results_to_frame_dict  # noqa: E402
from src.pipeline import ALL_SEQS, SEQ_ROOT  # noqa: E402
from src.utils.mot_io import read_mot_file  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import half_val_frames  # noqa: E402
from src.utils.visualization import VERDE, Visualizer  # noqa: E402


def crop_around(img, boxes, margin=0.6, size=(300, 420)):
    """Recorte centrado en la unión de las cajas, con margen, redimensionado a `size` (ancho, alto)."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
    x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
    w, h = x2 - x1, y2 - y1
    x1, x2 = int(max(x1 - margin * w, 0)), int(min(x2 + margin * w, img.shape[1]))
    y1, y2 = int(max(y1 - margin * h, 0)), int(min(y2 + margin * h, img.shape[0]))
    return cv2.resize(img[y1:y2, x1:x2], size)


def render_case(seq, offset, sw, gt_vis, tracks, vis):
    frames = [sw.last_frame_old, sw.frame]
    if sw.gap > 0:
        frames.insert(1, sw.last_frame_old + (sw.gap + 1) // 2)
    gt_boxes = [gt_vis[f][gt_vis[f][:, 4] == sw.gt_id, :4] for f in frames]
    union = np.vstack([b for b in gt_boxes if len(b)])
    panels = []
    for f, gt_box in zip(frames, gt_boxes):
        img = seq.image(f + offset)
        trk = tracks.get(f, np.empty((0, 6)))
        vis.draw_tracks(img, trk[np.isin(trk[:, 4], [sw.old_track_id, sw.new_track_id])])
        for b in gt_box:
            vis.draw_box(img, b, VERDE, dashed=True)
        panel = crop_around(img, union)
        vis.draw_text_lines(panel, [f"frame {f}"], origin=(8, 22))
        panels.append(panel)
    sheet = np.hstack(panels)
    title = np.full((36, sheet.shape[1], 3), 30, np.uint8)
    vis.draw_text_lines(title, [f"{seq.name}  GT {sw.gt_id}: id {sw.old_track_id} -> id {sw.new_track_id}"
                                f"  (hueco {sw.gap} frames)"], origin=(8, 24))
    return np.vstack([title, sheet])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="carpeta con data/<SEQ>.txt (split val_half)")
    parser.add_argument("--seqs", nargs="+", default=ALL_SEQS)
    parser.add_argument("--max-images", type=int, default=8, help="imágenes por secuencia")
    args = parser.parse_args()

    out_dir = Path(args.results) / "casos_falla"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = Visualizer(thickness=2, font_scale=0.55)
    summary = []

    for name in args.seqs:
        seq = MOTSequence(SEQ_ROOT / name)
        frames = half_val_frames(seq.num_frames)
        offset = frames[0] - 1
        # GT de val_half, renumerado igual que los resultados
        gt_vis = {f - offset: seq.gt(f) for f in frames if len(seq.gt(f))}
        tracks = results_to_frame_dict(read_mot_file(Path(args.results) / "data" / f"{name}.txt"))
        switches = find_id_switches(gt_vis, tracks)

        for k, sw in enumerate(switches):
            # visibilidad mínima de la persona entre el último frame con el id viejo y el cambio
            vis_values = [r[5] for f in range(sw.last_frame_old, sw.frame + 1) if f in gt_vis
                          for r in gt_vis[f] if int(r[4]) == sw.gt_id]
            summary.append({"seq": name, "frame": sw.frame, "gt_id": sw.gt_id, "old_id": sw.old_track_id,
                            "new_id": sw.new_track_id, "gap": sw.gap,
                            "min_visibility": round(float(min(vis_values)), 2)})
            if k < args.max_images:
                cv2.imwrite(str(out_dir / f"{name}_caso{k + 1}.png"), render_case(seq, offset, sw, gt_vis, tracks, vis))

        direct = sum(s.gap == 0 for s in switches)
        print(f"{name}: {len(switches)} cambios de identidad ({direct} directos, {len(switches) - direct} tras un hueco)")

    if summary:
        with open(out_dir / "resumen.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
        vis_arr = np.array([s["min_visibility"] for s in summary])
        gaps = np.array([s["gap"] for s in summary])
        print(f"\nTotal: {len(summary)} | tras un hueco: {np.mean(gaps > 0):.0%} | "
              f"visibilidad mínima < 0.5 durante el cambio: {np.mean(vis_arr < 0.5):.0%} | "
              f"hueco mediano (de los con hueco): {np.median(gaps[gaps > 0]) if (gaps > 0).any() else 0:.0f} frames")
    print(f"Imágenes y resumen en {out_dir}")


if __name__ == "__main__":
    main()
