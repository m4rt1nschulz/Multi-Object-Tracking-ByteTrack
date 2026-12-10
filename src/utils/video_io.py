"""Información de un video y conversión a carpeta de imágenes con el formato de MOT17.

La conversión deja la misma estructura que una secuencia de MOT17:

    <salida>/
    ├── img1/000001.jpg, 000002.jpg, ...
    └── seqinfo.ini        (nombre, FPS, número de frames, tamaño)

Así la carpeta se lee igual que MOT17: track_video.py acepta `--video <salida>/img1` y toma los FPS
reales desde seqinfo.ini (sin ese archivo supondría 30 FPS).

No hace falta convertir para correr el tracker (track_video.py lee .mp4/.mov directo); sirve como
plan B y para revisar frame a frame sin depender de que el video permita saltar a un frame exacto.
"""

from pathlib import Path

import cv2

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def video_info(path):
    """FPS, número de frames y tamaño de un video. ValueError si OpenCV no puede abrirlo."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el video {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV no puede abrir {path} (¿códec no soportado?)")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,           # algunos videos no informan FPS -> 30
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),   # aproximado según el contenedor
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def auto_stride(fps):
    """Videos de ~60 FPS se procesan a la mitad (1 de cada 2 frames); el resto, todos los frames."""
    return 2 if fps > 45 else 1


def video_to_frames(video, out_dir, stride=None, max_frames=None, quality=95):
    """Guarda 1 de cada `stride` frames del video en out_dir/img1 y escribe out_dir/seqinfo.ini.

    stride=None elige solo (auto_stride). max_frames limita los frames LEÍDOS del video.
    Devuelve un dict con los datos escritos en seqinfo.ini. No sobrescribe: si img1 ya tiene
    imágenes lanza FileExistsError (mezclar dos conversiones daría una secuencia incoherente).
    """
    info = video_info(video)
    stride = stride or auto_stride(info["fps"])
    if stride < 1:
        raise ValueError("stride debe ser >= 1")
    out_dir = Path(out_dir)
    img_dir = out_dir / "img1"
    if img_dir.is_dir() and any(p.suffix.lower() in IMAGE_EXTS for p in img_dir.iterdir()):
        raise FileExistsError(f"{img_dir} ya tiene imágenes: borra la carpeta o elige otra salida")
    img_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    written, k = 0, 0                    # k = índice del frame leído (desde 0)
    height = width = 0
    while max_frames is None or k < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if k % stride == 0:
            written += 1                 # nombres 1-indexados, como MOT17
            cv2.imwrite(str(img_dir / f"{written:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            height, width = frame.shape[:2]
        k += 1
    cap.release()
    if written == 0:
        raise ValueError(f"No se pudo leer ningún frame de {video}")

    seq = {
        "name": out_dir.name,
        "imDir": "img1",
        "frameRate": max(1, round(info["fps"] / stride)),   # FPS de la carpeta (ya submuestreada)
        "seqLength": written,
        "imWidth": width,
        "imHeight": height,
        "imExt": ".jpg",
    }
    lines = ["[Sequence]"] + [f"{key}={value}" for key, value in seq.items()]
    (out_dir / "seqinfo.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**seq, "stride": stride, "source_fps": info["fps"]}
