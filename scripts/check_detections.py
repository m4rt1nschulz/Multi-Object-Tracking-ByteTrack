"""¿Qué detecta el YOLOX? Verifica las detecciones contra TODAS las clases del GT de MOT17.

Para cada detección se busca la caja del GT (de cualquiera de las 12 clases anotadas) con mayor
IoU; con IoU >= 0.5 se le asigna esa clase. Se reporta, por rango de score, qué fracción cae en
personas, en vehículos u otros objetos, y cuántas no calzan con nada (posibles falsos positivos).
Además guarda un mosaico con las detecciones de score alto que NO son personas, para mirarlas.

Uso:
    uv run python scripts/check_detections.py --source yolox_ablation
Salida: results/check_detecciones/<source>/{resumen.csv, no_personas.png}
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import ALL_SEQS, SEQ_ROOT  # noqa: E402
from src.utils.boxes import xywh_to_xyxy  # noqa: E402
from src.utils.detection_check import MOT17_CLASSES, PERSON_CLASSES, classify_detections  # noqa: E402
from src.utils.mot_io import read_mot_file  # noqa: E402
from src.utils.sequence import MOTSequence  # noqa: E402

BANDS = [("score > 0.6 (D_high)", 0.6, 1.01), ("0.1 < score <= 0.6 (D_low)", 0.1, 0.6)]


def category(cls):
    if cls == 0:
        return "sin GT (posible FP)"
    return "persona" if cls in PERSON_CLASSES else MOT17_CLASSES.get(cls, f"clase {cls}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="yolox_ablation")
    parser.add_argument("--seqs", nargs="+", default=ALL_SEQS)
    parser.add_argument("--max-crops", type=int, default=40)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "check_detecciones" / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {name: Counter() for name, _, _ in BANDS}
    non_person = []  # (score, seq, frame, box, clase)

    for seq_name in args.seqs:
        seq = MOTSequence(SEQ_ROOT / seq_name)
        gt = read_mot_file(seq.seq_dir / "gt" / "gt.txt")
        gt[:, 2:6] = xywh_to_xyxy(gt[:, 2:6])
        gt_frames = gt[:, 0].astype(int)
        for frame, dets in seq.all_detections(args.source).items():
            classes, _ = classify_detections(dets[:, :4], gt[gt_frames == frame])
            for det, cls in zip(dets, classes):
                for name, lo, hi in BANDS:
                    if lo < det[4] <= hi:
                        counts[name][category(cls)] += 1
                if det[4] > 0.6 and cls not in PERSON_CLASSES and cls != 0:
                    non_person.append((det[4], seq_name, frame, det[:4], cls))

    rows = []
    for name, c in counts.items():
        total = sum(c.values())
        print(f"\n{name}: {total} detecciones")
        for cat, n in c.most_common():
            print(f"  {cat:<26}{n:>8}  ({100 * n / total:5.1f} %)")
            rows.append({"rango": name, "categoria": cat, "n": n, "porcentaje": round(100 * n / total, 2)})
    with open(out_dir / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Mosaico de las detecciones altas que calzan con objetos que no son personas
    non_person.sort(key=lambda r: -r[0])
    crops = []
    for score, seq_name, frame, box, cls in non_person[: args.max_crops]:
        img = MOTSequence(SEQ_ROOT / seq_name).image(frame)
        x1, y1, x2, y2 = (int(max(v, 0)) for v in box)
        crop = cv2.resize(img[y1:y2, x1:x2], (96, 192)) if x2 > x1 and y2 > y1 else np.zeros((192, 96, 3), np.uint8)
        cv2.putText(crop, f"{MOT17_CLASSES[cls][:10]} {score:.2f}", (2, 186), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, (255, 255, 255), 1, cv2.LINE_AA)
        crops.append(crop)
    if crops:
        while len(crops) % 10:
            crops.append(np.zeros_like(crops[0]))
        grid = np.vstack([np.hstack(crops[i:i + 10]) for i in range(0, len(crops), 10)])
        cv2.imwrite(str(out_dir / "no_personas.png"), grid)
    print(f"\nDetecciones altas sobre objetos que no son personas: {len(non_person)}")
    print(f"Resumen y mosaico en {out_dir}")


if __name__ == "__main__":
    main()
