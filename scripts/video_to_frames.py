"""Convierte un video (.mp4, .mov, ...) en una carpeta de imágenes con el formato de MOT17.

Plan B de la demo: track_video.py ya lee el video directo, pero con la carpeta se puede revisar
frame a frame de forma exacta. Salida: <salida>/img1/000001.jpg ... y <salida>/seqinfo.ini (FPS).

Uso (desde la raíz del repo):
    uv run python scripts/video_to_frames.py --video data/videos/nuevo.MP4
        # -> data/videos/nuevo_frames/img1/ ; luego:
    uv run python scripts/track_video.py --video data/videos/nuevo_frames/img1 --classes person
    uv run python scripts/video_to_frames.py --video v.mov --out data/videos/v --stride 1 --max-frames 600

Si el video es de ~60 FPS se guarda 1 de cada 2 frames (--stride automático), como hace la demo.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.video_io import video_info, video_to_frames  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="archivo de video")
    parser.add_argument("--out", default=None, help="carpeta de salida (por defecto <video>_frames al lado del video)")
    parser.add_argument("--stride", type=int, default=None, help="guardar 1 de cada N frames (por defecto: 2 si >45 FPS)")
    parser.add_argument("--max-frames", type=int, default=None, help="máximo de frames del video a leer")
    args = parser.parse_args()

    video = Path(args.video)
    out = Path(args.out) if args.out else video.with_name(video.stem + "_frames")
    try:
        info = video_info(video)
        print(f"{video.name}: {info['fps']:.1f} FPS, ~{info['frames']} frames, {info['width']}x{info['height']}")
        seq = video_to_frames(video, out, stride=args.stride, max_frames=args.max_frames)
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        sys.exit(f"Error: {e}")
    print(f"Guardados {seq['seqLength']} frames (1 de cada {seq['stride']}) en {out / 'img1'} "
          f"a {seq['frameRate']} FPS (seqinfo.ini)")
    print(f"Siguiente paso:\n  uv run python scripts/track_video.py --video \"{out / 'img1'}\" --classes person")


if __name__ == "__main__":
    main()
