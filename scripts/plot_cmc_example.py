"""Demo de la compensación del movimiento de cámara (CMC): qué hace la homografía y para qué sirve.

Modo visual (por defecto), en una secuencia con cámara en movimiento, 4 paneles:
    1. Puntos del fondo emparejados entre el frame f - gap y el frame f (flechas): verdes = los que
       RANSAC acepta (siguen el movimiento de la cámara), rojos = descartados; las personas
       detectadas (gris) se enmascaran porque se mueven distinto que la cámara.
    2. Predicciones del Kalman en el frame f con y sin CMC (BYTE corrido desde el inicio de la mitad
       de validación): rojo = sin CMC, verde = con CMC, blanco punteado = detecciones. Con CMC la
       predicción cae encima de la persona.
    3. |frame f - frame f-gap| sin compensar: el fondo aparece porque la cámara se movió.
    4. |frame f - frame f-gap transformado con H|: el fondo lejano casi desaparece (H es correcta)
       y quedan las personas, que sí se movieron, y los objetos cercanos: una homografía supone una
       escena plana (o una cámara que solo rota); si la cámara avanza, lo cercano se desplaza
       distinto que lo lejano (paralaje). Es una limitación del modelo, a discutir en el informe.
    Si no se da --frame, se elige el frame de la mitad de validación donde la cámara más se mueve.
    El gap (5 por defecto) exagera el movimiento para que se vea; el tracker usa frames consecutivos.

Modo stats: para cada secuencia, IoU medio entre la predicción del Kalman y su detección asociada, y
% de tracks seguidos que pierden su detección, sin y con CMC (BYTE, mitad de validación).
Guarda results/cmc/cmc.csv.

Uso (desde la raíz del repo):
    uv run python scripts/plot_cmc_example.py
    uv run python scripts/plot_cmc_example.py --seq MOT17-13 --frame 600
    uv run python scripts/plot_cmc_example.py --mode stats
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cmc.camera_motion import CameraMotionEstimator  # noqa: E402
from src.pipeline import ALL_SEQS, MOVING_CAMERA, SEQ_ROOT, build_tracker, get_homographies, track_sequence  # noqa: E402
from src.tracker.matching import iou_matrix  # noqa: E402
from src.tracker.track import TrackState  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import half_val_frames  # noqa: E402
from src.utils.visualization import BLANCO, GRIS, Visualizer  # noqa: E402

VERDE, ROJO = (60, 200, 60), (60, 60, 230)
PANEL_W, PANEL_H = 960, 540


def camera_shift(H, w, h):
    """Cuántos píxeles se desplaza el centro de la imagen según H (magnitud del movimiento de cámara)."""
    c = np.array([w / 2, h / 2, 1.0])
    p = H @ c
    return float(np.hypot(*(p[:2] / p[2] - c[:2])))


def run_byte(seq, homographies, stop_frame=None):
    """BYTE en la mitad de validación. Devuelve {frame: last_associations} (hasta stop_frame)."""
    tracker = build_tracker("byte")
    assoc = {}

    def record(frame, dets, outputs):
        assoc[frame] = tracker.last_associations
        return frame != stop_frame          # False -> track_sequence se detiene

    track_sequence(seq, tracker, split="val_half", homographies=homographies, on_frame=record)
    return assoc


def matched_ious(associations):
    """IoU entre la caja predicha y la detección de cada par asociado (todas las asociaciones)."""
    ious = []
    for a in associations:
        for i, j in a["matches"]:
            ious.append(iou_matrix(a["track_boxes"][i][None], a["detections"][j][None, :4])[0, 0])
    return ious


def lost_tracked(associations):
    """(tracks que venían TRACKED, cuántos de ellos no se asociaron en ninguna etapa)."""
    first = associations[0]
    matched = {t for a in associations for t in (a["track_ids"][i] for i, _ in a["matches"])}
    tracked = [t for t, st in zip(first["track_ids"], first["track_states"]) if st == TrackState.TRACKED]
    return len(tracked), sum(t not in matched for t in tracked)


# ------------------------------------------------------------------ visual
def panel_text(img, lines):
    img[:16 + 32 * len(lines)] = (img[:16 + 32 * len(lines)] * 0.35).astype(img.dtype)
    Visualizer(font_scale=0.6).draw_text_lines(img, lines)
    return img


def visual_mode(args):
    seq = MOTSequence(SEQ_ROOT / args.seq)
    frames = half_val_frames(seq.num_frames)
    homographies = get_homographies(seq, frames, args.source)          # caché de results/cache
    w, h = seq.info["width"], seq.info["height"]
    if args.frame is None:
        candidates = [f for f in frames if f - args.gap >= frames[0] + 1]
        args.frame = max(candidates, key=lambda f: camera_shift(homographies[f], w, h))
    f, f0 = args.frame, args.frame - args.gap
    if f not in homographies or f0 < 1:
        sys.exit(f"--frame debe estar en la mitad de validación ({frames[0] + args.gap}-{frames[-1]})")
    img0, img1 = seq.image(f0), seq.image(f)
    dets1 = seq.detections(f, source=args.source)

    # 1. Puntos emparejados (homografía directa de f0 a f, con las personas enmascaradas)
    est = CameraMotionEstimator()
    est.estimate(img0, seq.detections(f0, source=args.source, min_score=0.3)[:, :4])
    H = est.estimate(img1, dets1[dets1[:, 4] > 0.3, :4])
    p1 = img1.copy()
    vis = Visualizer(thickness=3)
    vis.draw_detections(p1, dets1[dets1[:, 4] > 0.3], color=GRIS, show_score=False, dashed=True)
    m = est.last_match
    n_in = n_tot = 0
    if m is not None:
        rng = np.random.default_rng(0)
        n_tot, n_in = len(m["inliers"]), int(m["inliers"].sum())
        for idx in rng.permutation(n_tot)[:250]:                       # muestra (si no, no se ve nada)
            color = VERDE if m["inliers"][idx] else ROJO
            a, b = tuple(int(v) for v in m["src"][idx]), tuple(int(v) for v in m["dst"][idx])
            cv2.arrowedLine(p1, a, b, color, 2, tipLength=0.3)
            cv2.circle(p1, b, 3, color, -1)
    p1 = panel_text(cv2.resize(p1, (PANEL_W, PANEL_H)),
                    [f"1. Puntos del fondo, frame {f0} -> {f}: {n_tot} pares",
                     f"verde: {n_in} aceptados por RANSAC | rojo: descartados | gris: personas (enmascaradas)"])

    # 2. Predicciones del Kalman con y sin CMC en el frame f
    lines = [f"2. Prediccion del Kalman en el frame {f}"]
    p2 = img1.copy()
    vis.draw_detections(p2, dets1[dets1[:, 4] > 0.6], color=BLANCO, show_score=False, dashed=True)
    for label, hom, color in (("sin CMC", None, ROJO), ("con CMC", homographies, VERDE)):
        assoc = run_byte(seq, hom, stop_frame=f)[f]
        for box in assoc[0]["track_boxes"]:
            vis.draw_box(p2, box, color)
        ious = matched_ious(assoc)
        tracked, lost = lost_tracked(assoc)
        lines.append(f"{'rojo' if color == ROJO else 'verde'} {label}: IoU medio con su deteccion "
                     f"{np.mean(ious) if ious else 0:.2f} | seguidos sin deteccion: {lost}/{tracked}")
    lines.append("blanco punteado: detecciones")
    p2 = panel_text(cv2.resize(p2, (PANEL_W, PANEL_H)), lines)

    # 3 y 4. Diferencia entre frames sin y con compensación
    g0, g1 = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32) for i in (img0, img1))
    warped = cv2.warpPerspective(g0, H, (w, h))
    valid = cv2.warpPerspective(np.ones_like(g0), H, (w, h)) > 0.5    # zona cubierta por el frame transformado
    d_before = np.abs(g1 - g0)
    d_after = np.where(valid, np.abs(g1 - warped), 0)
    panels = []
    for k, (d, txt) in enumerate(((d_before, "sin compensar"), (d_after, "compensada con la homografia"))):
        heat = cv2.applyColorMap(np.clip(d * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        mean = float(d[valid].mean())
        note = ("el fondo aparece: la camara se movio" if k == 0 else
                "el fondo lejano se alinea; quedan personas y objetos cercanos (paralaje)")
        panels.append(panel_text(cv2.resize(heat, (PANEL_W, PANEL_H)),
                                 [f"{3 + k}. |frame {f} - frame {f0}| {txt}", f"diferencia media {mean:.1f} | {note}"]))

    sheet = np.vstack([np.hstack([p1, p2]), np.hstack(panels)])
    print(f"{seq.name}: frame {f} (gap {args.gap}), desplazamiento de cámara entre frames consecutivos: "
          f"{camera_shift(homographies[f], w, h):.1f} px")
    print("\n".join(lines[1:3]))
    if args.save:
        cv2.imwrite(args.save, sheet)
        print(f"Guardado en {args.save}")
    if not args.no_window:
        Visualizer.show(Visualizer.resize(sheet, args.scale), "CMC: homografia entre frames (tecla para cerrar)")


# ------------------------------------------------------------------ estadísticas
def stats_mode(args):
    out_dir = REPO_ROOT / "results" / "cmc"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'secuencia':<11}{'cámara':<8}{'IoU pred-det sin / con CMC':>28}{'seguidos sin det. sin / con CMC':>34}")
    for name in args.seqs:
        seq = MOTSequence(SEQ_ROOT / name)
        homographies = get_homographies(seq, half_val_frames(seq.num_frames), args.source)
        result = {}
        for label, hom in (("sin", None), ("con", homographies)):
            ious, tracked, lost = [], 0, 0
            for assoc in run_byte(seq, hom).values():
                ious += matched_ious(assoc)
                t, l_ = lost_tracked(assoc)
                tracked, lost = tracked + t, lost + l_
            result[label] = (float(np.mean(ious)), 100 * lost / max(tracked, 1))
        camera = "móvil" if name in MOVING_CAMERA else "fija"
        print(f"{name:<11}{camera:<8}{result['sin'][0]:>16.3f} / {result['con'][0]:.3f}"
              f"{result['sin'][1]:>24.1f} % / {result['con'][1]:.1f} %")
        rows.append({"seq": name, "camara": camera, "iou_sin_cmc": round(result["sin"][0], 3),
                     "iou_con_cmc": round(result["con"][0], 3), "pct_perdidos_sin_cmc": round(result["sin"][1], 1),
                     "pct_perdidos_con_cmc": round(result["con"][1], 1)})
    with open(out_dir / "cmc.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nGuardado en {out_dir / 'cmc.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["visual", "stats"], default="visual")
    parser.add_argument("--seq", default="MOT17-10", help="modo visual (cámara móvil: 05, 10, 11, 13)")
    parser.add_argument("--frame", type=int, default=None, help="modo visual (por defecto: donde más se mueve)")
    parser.add_argument("--gap", type=int, default=5, help="modo visual: frames entre las dos imágenes")
    parser.add_argument("--source", default="yolox_ablation")
    parser.add_argument("--seqs", nargs="+", default=ALL_SEQS, help="modo stats")
    parser.add_argument("--scale", type=float, default=0.75, help="escala de la ventana")
    parser.add_argument("--save", default=None, help="modo visual: guardar la imagen (.png)")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    visual_mode(args) if args.mode == "visual" else stats_mode(args)


if __name__ == "__main__":
    main()
