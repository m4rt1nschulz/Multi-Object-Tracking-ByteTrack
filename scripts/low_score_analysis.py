"""Reproducción de la Fig. 4 del paper: ¿las detecciones bajas que usa BYTE son personas reales?

Para cada secuencia (mitad de validación) se cuentan:
    TP_all / FP_all   : detecciones bajas (0.1 < score <= 0.6) que son / no son una persona del GT
    TP_BYTE / FP_BYTE : de ellas, las que BYTE asoció en su 2ª asociación
"Persona del GT" = IoU >= 0.5 con una caja de clase peatón / persona en vehículo / persona
estática / distractor. Si BYTE funciona, la proporción de TP entre las que usa debe ser mucho
mayor que entre todas las bajas (el paper lo muestra incluso para MOT17-02).

Uso:
    uv run python scripts/low_score_analysis.py --source yolox_ablation
Salida: results/bajas/<source>/{bajas.csv, bajas.png}
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import ALL_SEQS, SEQ_ROOT, build_tracker  # noqa: E402
from src.utils.boxes import xywh_to_xyxy  # noqa: E402
from src.utils.detection_check import PERSON_CLASSES, classify_detections  # noqa: E402
from src.utils.mot_io import read_mot_file  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import half_val_frames  # noqa: E402

TP_COLOR, FP_COLOR = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def tp_fp(dets, gt_frame):
    if len(dets) == 0:
        return 0, 0
    classes, _ = classify_detections(dets[:, :4], gt_frame)
    is_person = np.isin(classes, list(PERSON_CLASSES))
    return int(is_person.sum()), int((~is_person).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="yolox_ablation")
    parser.add_argument("--low-thresh", type=float, default=0.1)
    parser.add_argument("--det-thresh", type=float, default=0.6)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "bajas" / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ALL_SEQS:
        seq = MOTSequence(SEQ_ROOT / name)
        gt = read_mot_file(seq.seq_dir / "gt" / "gt.txt")
        gt[:, 2:6] = xywh_to_xyxy(gt[:, 2:6])
        tracker = build_tracker("byte", args.det_thresh, args.low_thresh)
        c = dict(TP_all=0, FP_all=0, TP_BYTE=0, FP_BYTE=0)
        for frame in half_val_frames(seq.num_frames):
            dets = seq.detections(frame, source=args.source)
            gt_frame = gt[gt[:, 0] == frame]
            low = dets[(dets[:, 4] > args.low_thresh) & (dets[:, 4] <= args.det_thresh)]
            tp, fp = tp_fp(low, gt_frame)
            c["TP_all"] += tp
            c["FP_all"] += fp
            tracker.update(dets)
            tp, fp = tp_fp(tracker.last_used_low, gt_frame)
            c["TP_BYTE"] += tp
            c["FP_BYTE"] += fp
        prec_all = c["TP_all"] / max(c["TP_all"] + c["FP_all"], 1)
        prec_byte = c["TP_BYTE"] / max(c["TP_BYTE"] + c["FP_BYTE"], 1)
        print(f"{name}: todas las bajas TP {c['TP_all']:>5} / FP {c['FP_all']:>5} ({100 * prec_all:4.1f} % TP) | "
              f"usadas por BYTE TP {c['TP_BYTE']:>5} / FP {c['FP_BYTE']:>4} ({100 * prec_byte:4.1f} % TP)")
        rows.append({"seq": name, **c, "pct_TP_all": round(100 * prec_all, 1),
                     "pct_TP_BYTE": round(100 * prec_byte, 1)})

    with open(out_dir / "bajas.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, len(rows), figsize=(2.1 * len(rows), 3.2))
    for ax, r in zip(axes, rows):
        x = np.array([0, 1])
        ax.bar(x - 0.18, [r["TP_all"], r["TP_BYTE"]], width=0.34, color=TP_COLOR, label="TP (persona)")
        ax.bar(x + 0.18, [r["FP_all"], r["FP_BYTE"]], width=0.34, color=FP_COLOR, label="FP (fondo)")
        ax.set_xticks(x)
        ax.set_xticklabels(["todas\nbajas", "usadas\npor BYTE"], fontsize=8, color=INK_2)
        ax.set_title(r["seq"], color=INK, fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(f"Detecciones bajas (0.1–0.6): todas vs las que usa BYTE — MOT17 half-val ({args.source})",
                 color=INK, x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "bajas.png", dpi=200, bbox_inches="tight")
    print(f"\nGuardado en {out_dir}")


if __name__ == "__main__":
    main()
