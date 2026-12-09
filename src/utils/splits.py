"""Partición half-val de MOT17 usada en el paper (protocolo de ablation).

Convención del repo oficial (tools/convert_mot17_to_coco.py), en frames MOT 1-indexados,
para una secuencia de N imágenes:
    train_half = frames 1 .. N//2 + 1
    val_half   = frames N//2 + 2 .. N      (se renumeran desde 1 para evaluar)
Ejemplo: N = 1050 (MOT17-04) -> val_half = frames 527 .. 1050 (524 frames).
"""


def half_val_frames(num_frames):
    """Frames (1-indexados, originales) que forman la mitad de validación."""
    return range(num_frames // 2 + 2, num_frames + 1)


def half_train_frames(num_frames):
    return range(1, num_frames // 2 + 2)


def frames_for_split(num_frames, split):
    if split == "full":
        return range(1, num_frames + 1)
    if split == "val_half":
        return half_val_frames(num_frames)
    if split == "train_half":
        return half_train_frames(num_frames)
    raise ValueError(f"split desconocido: {split}")
