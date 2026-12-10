"""Demo del término de apariencia: ¿qué "ve" el embedder (ResNet-18 preentrenada en ImageNet)?

Se usan las cajas del ground truth (personas con visibilidad >= --min-vis), así se sabe quién es
quién y se puede medir si la apariencia acierta.

Modos:
    grid (por defecto): personas del frame t (filas) vs personas del frame t + gap (columnas, en
        orden aleatorio). Cada celda = similitud coseno entre los embeddings de los dos recortes
        (verde = más parecidos, rojo = menos; la escala de color va del mínimo al máximo de la
        tabla). Recuadro blanco = la columna más parecida de cada fila; "OK" / "X" = si es la misma
        persona según el GT; recuadro verde = dónde estaba la persona correcta cuando la apariencia
        se equivocó.
    stats: % de personas re-identificadas correctamente tras `gap` frames usando solo IoU, solo
        apariencia, o ambas combinadas como en el tracker (w * IoU + (1 - w) * similitud), para
        varios gaps y muchas parejas de frames. Guarda CSV y figura en results/apariencia_reid/.

Uso (desde la raíz del repo):
    uv run python scripts/plot_appearance_example.py
    uv run python scripts/plot_appearance_example.py --seq MOT17-04 --frame 300 --gap 60
    uv run python scripts/plot_appearance_example.py --mode stats
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.appearance.embedder import AppearanceEmbedder  # noqa: E402
from src.pipeline import ALL_SEQS, SEQ_ROOT  # noqa: E402
from src.tracker.matching import iou_matrix  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.visualization import BLANCO, Visualizer  # noqa: E402

THUMB_W, THUMB_H = 72, 144   # tamaño de cada recorte en la grilla (proporción de persona de pie)
MIN_WIDTH = 820              # ancho mínimo de la imagen (para que quepa el título)
VERDE_OK, ROJO_X = (80, 200, 80), (60, 60, 230)


# ------------------------------------------------------------------ datos
def people(seq, frame, min_vis):
    """Personas del GT en el frame con visibilidad >= min_vis: (cajas (N,4), ids (N,))."""
    gt = seq.gt(frame)
    gt = gt[gt[:, 5] >= min_vis]
    return gt[:, :4], gt[:, 4].astype(int)


def top1_hits(score, ids_a, ids_b, rows):
    """Para cada fila de `rows`, ¿la columna de mayor puntaje es la misma persona? (puntaje 0 = falla)."""
    hits = 0
    for i in rows:
        j = int(np.argmax(score[i]))
        hits += int(score[i, j] > 0 and ids_b[j] == ids_a[i])
    return hits


# ------------------------------------------------------------------ grilla
def thumbnail(img, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = np.clip([x1, x2], 0, w - 1)
    y1, y2 = np.clip([y1, y2], 0, h - 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((THUMB_H, THUMB_W, 3), np.uint8)
    return cv2.resize(img[y1:y2, x1:x2], (THUMB_W, THUMB_H))


def sim_color(t):
    """t en [0, 1] -> BGR de rojo (0) a amarillo (0.5) a verde (1)."""
    t = float(np.clip(t, 0, 1))
    return (40, int(80 + 175 * min(1, 2 * t)), int(80 + 175 * min(1, 2 * (1 - t))))


def draw_grid(img_a, img_b, boxes_a, ids_a, boxes_b, ids_b, sim, title_lines):
    n_rows, n_cols = len(boxes_a), len(boxes_b)
    header = 34 * len(title_lines) + 16
    width = max(THUMB_W * (n_cols + 1), MIN_WIDTH)
    canvas = np.full((header + THUMB_H * (n_rows + 1), width, 3), 30, np.uint8)
    y0 = header
    for j in range(n_cols):                                   # encabezados: personas en t + gap
        canvas[y0:y0 + THUMB_H, THUMB_W * (j + 1):THUMB_W * (j + 2)] = thumbnail(img_b, boxes_b[j])
    lo, hi = float(sim.min()), float(sim.max())
    for i in range(n_rows):
        top = y0 + THUMB_H * (i + 1)
        canvas[top:top + THUMB_H, :THUMB_W] = thumbnail(img_a, boxes_a[i])
        best = int(np.argmax(sim[i]))
        for j in range(n_cols):
            x = THUMB_W * (j + 1)
            t = (sim[i, j] - lo) / max(hi - lo, 1e-6)
            cv2.rectangle(canvas, (x + 2, top + 2), (x + THUMB_W - 3, top + THUMB_H - 3), sim_color(t), -1)
            cv2.putText(canvas, f"{sim[i, j]:.2f}", (x + 10, top + THUMB_H // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (20, 20, 20), 1, cv2.LINE_AA)
        x_best = THUMB_W * (best + 1)
        cv2.rectangle(canvas, (x_best + 1, top + 1), (x_best + THUMB_W - 2, top + THUMB_H - 2), BLANCO, 3)
        correct = ids_b[best] == ids_a[i]
        cv2.putText(canvas, "OK" if correct else "X", (x_best + 20, top + THUMB_H - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, VERDE_OK if correct else ROJO_X, 2, cv2.LINE_AA)
        if not correct and ids_a[i] in ids_b:                 # dónde estaba la persona correcta
            x_ok = THUMB_W * (int(np.flatnonzero(ids_b == ids_a[i])[0]) + 1)
            cv2.rectangle(canvas, (x_ok + 1, top + 1), (x_ok + THUMB_W - 2, top + THUMB_H - 2), VERDE_OK, 3)
    Visualizer(font_scale=0.6).draw_text_lines(canvas, title_lines, origin=(12, 30))
    return canvas


def grid_mode(args, embedder):
    seq = MOTSequence(SEQ_ROOT / args.seq)
    t0, t1 = args.frame, args.frame + args.gap
    boxes_a, ids_a = people(seq, t0, args.min_vis)
    boxes_b, ids_b = people(seq, t1, args.min_vis)
    keep = np.isin(ids_a, ids_b)                               # filas: personas presentes en ambos frames
    boxes_a, ids_a = boxes_a[keep][: args.max_people], ids_a[keep][: args.max_people]
    if len(ids_a) == 0:
        sys.exit("No hay personas visibles en ambos frames: prueba otro --frame o un --gap menor")
    # columnas: esas mismas personas + otras del frame t + gap, en orden aleatorio
    others = np.flatnonzero(~np.isin(ids_b, ids_a))[: max(0, args.max_cols - len(ids_a))]
    cols = np.concatenate([np.flatnonzero(np.isin(ids_b, ids_a)), others])
    cols = np.random.default_rng(args.seed).permutation(cols)
    boxes_b, ids_b = boxes_b[cols], ids_b[cols]

    img_a, img_b = seq.image(t0), seq.image(t1)
    emb_a, emb_b = embedder(img_a, boxes_a), embedder(img_b, boxes_b)
    sim = emb_a @ emb_b.T                                      # similitud coseno (vectores de norma 1)
    iou = iou_matrix(boxes_a, boxes_b)
    rows = range(len(ids_a))
    hits_app, hits_iou = top1_hits(sim, ids_a, ids_b, rows), top1_hits(iou, ids_a, ids_b, rows)
    title = [f"{seq.name}: frame {t0} (filas) vs frame {t1} (columnas), gap {args.gap}",
             f"aciertos por apariencia: {hits_app}/{len(ids_a)} | por IoU: {hits_iou}/{len(ids_a)}"]
    print(title[1])
    canvas = draw_grid(img_a, img_b, boxes_a, ids_a, boxes_b, ids_b, sim, title)
    if args.save:
        cv2.imwrite(args.save, canvas)
        print(f"Guardado en {args.save}")
    if not args.no_window:
        # se reduce solo lo que se muestra (no lo guardado) para que la grilla quepa en la pantalla
        scale = min(1.0, args.max_height / canvas.shape[0])
        Visualizer.show(Visualizer.resize(canvas, scale), "Apariencia: similitud coseno (tecla para cerrar)")


# ------------------------------------------------------------------ estadísticas
def stats_mode(args, embedder):
    out_dir = REPO_ROOT / "results" / "apariencia_reid"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.replot:                                    # solo redibujar la figura desde el CSV
        with open(out_dir / "reid.csv", newline="") as f:
            rows = [{k: (int(v) if k in ("gap", "personas") else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        plot_stats(rows, args, out_dir / "reid.png")
        print(f"Figura redibujada en {out_dir / 'reid.png'}")
        return
    gaps = args.gaps
    totals = {g: {"n": 0, "iou": 0, "app": 0, "comb": 0} for g in gaps}
    for name in args.seqs:
        seq = MOTSequence(SEQ_ROOT / name)
        cache = {}

        def frame_data(f):
            if f not in cache:
                boxes, ids = people(seq, f, args.min_vis)
                cache[f] = (boxes, ids, embedder(seq.image(f), boxes))
            return cache[f]

        for t0 in range(1, seq.num_frames - max(gaps) + 1, args.step):
            boxes_a, ids_a, emb_a = frame_data(t0)
            for g in gaps:
                boxes_b, ids_b, emb_b = frame_data(t0 + g)
                rows = np.flatnonzero(np.isin(ids_a, ids_b))
                if len(rows) == 0 or len(ids_b) == 0:
                    continue
                sim, iou = emb_a @ emb_b.T, iou_matrix(boxes_a, boxes_b)
                comb = args.weight * iou + (1 - args.weight) * sim
                tot = totals[g]
                tot["n"] += len(rows)
                tot["iou"] += top1_hits(iou, ids_a, ids_b, rows)
                tot["app"] += top1_hits(sim, ids_a, ids_b, rows)
                tot["comb"] += top1_hits(comb, ids_a, ids_b, rows)
        print(f"  {name} listo")

    rows_csv = []
    print(f"\n% de personas re-identificadas tras `gap` frames (top-1 entre todas las visibles), "
          f"w = {args.weight}")
    print(f"{'gap':>5}{'personas':>10}{'solo IoU':>10}{'solo apariencia':>17}{'combinado':>11}")
    for g in gaps:
        t = totals[g]
        pct = {k: 100 * t[k] / max(t["n"], 1) for k in ("iou", "app", "comb")}
        print(f"{g:>5}{t['n']:>10}{pct['iou']:>10.1f}{pct['app']:>17.1f}{pct['comb']:>11.1f}")
        rows_csv.append({"gap": g, "personas": t["n"], "solo_iou": round(pct["iou"], 1),
                         "solo_apariencia": round(pct["app"], 1), "combinado": round(pct["comb"], 1)})
    with open(out_dir / "reid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    plot_stats(rows_csv, args, out_dir / "reid.png")
    print(f"\nGuardado en {out_dir}")


def plot_stats(rows, args, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink_2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    series = [("solo_iou", "solo IoU", "#257de0", "o"), ("solo_apariencia", "solo apariencia", "#f47230", "s"),
              ("combinado", f"combinado (w = {args.weight})", "#00b894", "^")]
    gaps = [r["gap"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for key, label, color, marker in series:
        ys = [float(r[key]) for r in rows]
        ax.plot(gaps, ys, color=color, marker=marker, markersize=8, linewidth=2, label=label)
    # etiquetas directas al final de cada línea, separadas al menos 6 puntos para que no se tapen
    ends = sorted(((float(rows[-1][key]), label) for key, label, _, _ in series), reverse=True)
    placed = []
    for y, label in ends:
        y_text = min(y, placed[-1] - 6) if placed else y
        placed.append(y_text)
        ax.annotate(label, (gaps[-1], y), xytext=(gaps[-1] * 1.12, y_text), textcoords="data",
                    va="center", color=ink, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(gaps)
    ax.set_xticklabels([str(g) for g in gaps])
    ax.set_xlabel("frames entre las dos imágenes (gap)", color=ink_2)
    ax.set_ylabel("% re-identificadas (top-1)", color=ink_2)
    ax.set_ylim(0, 100)
    ax.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=ink_2)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("¿Quién es quién después de `gap` frames? IoU vs apariencia (ResNet-18 ImageNet)",
                 color=ink, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["grid", "stats"], default="grid")
    parser.add_argument("--seq", default="MOT17-09", help="modo grid")
    parser.add_argument("--frame", type=int, default=250, help="modo grid: frame t")
    parser.add_argument("--gap", type=int, default=30, help="modo grid: frames entre las dos imágenes")
    parser.add_argument("--max-people", type=int, default=8, help="modo grid: filas")
    parser.add_argument("--max-cols", type=int, default=12, help="modo grid: columnas")
    parser.add_argument("--min-vis", type=float, default=0.5, help="visibilidad mínima en el GT (0-1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seqs", nargs="+", default=ALL_SEQS, help="modo stats")
    parser.add_argument("--gaps", nargs="+", type=int, default=[1, 5, 15, 30, 60], help="modo stats")
    parser.add_argument("--step", type=int, default=50, help="modo stats: cada cuántos frames tomar un t")
    parser.add_argument("--weight", type=float, default=0.3, help="peso del IoU al combinar (como en el tracker)")
    parser.add_argument("--replot", action="store_true", help="modo stats: solo redibujar la figura desde el CSV")
    parser.add_argument("--save", default=None, help="modo grid: guardar la imagen (.png)")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--max-height", type=int, default=900,
                        help="modo grid: alto máximo de la ventana en píxeles (se reduce si no cabe)")
    args = parser.parse_args()

    embedder = None if args.replot else AppearanceEmbedder("resnet18")
    if args.mode == "grid":
        grid_mode(args, embedder)
    else:
        stats_mode(args, embedder)


if __name__ == "__main__":
    main()
