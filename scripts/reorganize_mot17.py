"""Reorganiza MOT17/train en una carpeta por secuencia (COPIA; no borra ni modifica nada).

Antes:  data/MOT17/train/MOT17-04-DPM/, MOT17-04-FRCNN/, MOT17-04-SDP/   (img1 y gt idénticos x3)
        data/MOT17/detecciones_yolox/MOT17-04-yolox.txt
Después: data/MOT17/secuencias/MOT17-04/{img1/, gt/gt.txt, seqinfo.ini, det/{frcnn,dpm,sdp,yolox}.txt}

Las imágenes, el gt y el seqinfo se toman de la carpeta -FRCNN. Las carpetas originales quedan
intactas: se pueden borrar a mano después de verificar el resultado.

Uso:
    python scripts/reorganize_mot17.py --dry-run     # solo muestra qué haría
    python scripts/reorganize_mot17.py
"""

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MOT17 = REPO_ROOT / "data" / "MOT17"
SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
DETECTORS = {"FRCNN": "frcnn", "DPM": "dpm", "SDP": "sdp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--src", default=MOT17 / "train", type=Path)
    parser.add_argument("--yolox", default=MOT17 / "detecciones_yolox", type=Path)
    parser.add_argument("--dst", default=MOT17 / "secuencias", type=Path)
    args = parser.parse_args()

    def copy(src, dst, is_dir=False):
        print(f"{'[dry-run] ' if args.dry_run else ''}{src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}")
        if args.dry_run:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if is_dir:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    for seq in SEQUENCES:
        base = args.src / f"{seq}-FRCNN"
        if not base.exists():
            print(f"(falta {base}, se omite {seq})")
            continue
        out = args.dst / seq

        if (out / "img1").exists():
            print(f"{seq}: img1 ya existe, no se copia de nuevo")
        else:
            copy(base / "img1", out / "img1", is_dir=True)
        copy(base / "gt" / "gt.txt", out / "gt" / "gt.txt")

        # seqinfo.ini con el nombre sin sufijo de detector
        print(f"{'[dry-run] ' if args.dry_run else ''}seqinfo.ini -> {(out / 'seqinfo.ini').relative_to(REPO_ROOT)}")
        if not args.dry_run:
            text = (base / "seqinfo.ini").read_text().replace(f"name={seq}-FRCNN", f"name={seq}")
            (out / "seqinfo.ini").write_text(text)

        for folder_suffix, name in DETECTORS.items():
            det = args.src / f"{seq}-{folder_suffix}" / "det" / "det.txt"
            if det.exists():
                copy(det, out / "det" / f"{name}.txt")

        yolox = args.yolox / f"{seq}-yolox.txt"
        if yolox.exists():
            copy(yolox, out / "det" / "yolox.txt")
        else:
            print(f"{seq}: aún no hay detecciones YOLOX ({yolox.name})")


if __name__ == "__main__":
    main()
