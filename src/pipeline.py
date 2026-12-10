"""Correr un tracker sobre una secuencia MOT17 (con CMC y apariencia opcionales) y guardar resultados.

Las homografías (CMC) y los embeddings (apariencia) son caros de calcular y no dependen de los
umbrales del tracker, así que se calculan una vez por secuencia y se guardan en caché
(results/cache/*.npz) para poder correr muchos experimentos rápido.

Ojo: la caché se identifica por secuencia, fuente, frames (y arquitectura / score mínimo), no por
el contenido del archivo de detecciones. Las detecciones de este proyecto son fijas (se extrajeron
una vez con el notebook 03); si alguna vez se regeneran, hay que borrar results/cache/.
"""

from pathlib import Path

import numpy as np

from src.tracker.byte_tracker import BYTETracker
from src.tracker.sort import SORTTracker
from src.utils.boxes import xyxy_to_xywh
from src.utils.sequence import DEFAULT_SOURCE
from src.utils.splits import frames_for_split

REPO_ROOT = Path(__file__).resolve().parents[1]
SEQ_ROOT = REPO_ROOT / "data" / "MOT17" / "secuencias"
CACHE_DIR = REPO_ROOT / "results" / "cache"
ALL_SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
MOVING_CAMERA = ["MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"]  # el resto: cámara fija


def build_tracker(kind="byte", det_thresh=0.6, low_thresh=0.1, iou_threshold=0.2, max_lost=30,
                  use_appearance=False, appearance_weight=0.5, appearance_threshold=None,
                  new_track_thresh=None, kalman_std_vel=None, **byte_kwargs):
    """byte_kwargs: opciones propias de BYTE (iou_threshold_low, second_assoc_lost)."""
    from src.tracker.kalman_filter import KalmanFilter
    common = dict(det_thresh=det_thresh, iou_threshold=iou_threshold, max_lost=max_lost,
                  use_appearance=use_appearance, appearance_weight=appearance_weight,
                  appearance_threshold=appearance_threshold, new_track_thresh=new_track_thresh,
                  kalman=KalmanFilter(std_vel=kalman_std_vel) if kalman_std_vel else None)
    if kind == "sort":
        return SORTTracker(**common)
    if kind == "byte":
        return BYTETracker(low_thresh=low_thresh, **common, **byte_kwargs)
    raise ValueError(kind)


# ------------------------------------------------------------------ caché
def _save_frame_dict(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{str(k): v for k, v in data.items()})


def _load_frame_dict(path):
    with np.load(path) as f:
        return {int(k): f[k] for k in f.files}


def get_homographies(seq, frames, source, recompute=False):
    """{frame: H (frame-1 -> frame)} con caché por secuencia."""
    from src.cmc.camera_motion import compute_homographies
    path = CACHE_DIR / f"cmc_{seq.name}_{source}_{frames[0]}-{frames[-1]}.npz"
    if path.exists() and not recompute:
        return _load_frame_dict(path)
    data = compute_homographies(seq, frames, source=source)
    _save_frame_dict(path, data)
    return data


def get_embeddings(seq, frames, source, min_score, arch="resnet18", embedder=None, recompute=False):
    """{frame: (N, D)} embeddings de seq.detections(frame, source, min_score), mismo orden."""
    path = CACHE_DIR / f"emb_{seq.name}_{source}_{arch}_s{min_score}_{frames[0]}-{frames[-1]}.npz"
    if path.exists() and not recompute:
        return _load_frame_dict(path)
    if embedder is None:
        from src.appearance.embedder import AppearanceEmbedder
        embedder = AppearanceEmbedder(arch)
    data = {}
    for frame in frames:
        dets = seq.detections(frame, source=source, min_score=min_score)
        data[frame] = embedder(seq.image(frame), dets[:, :4]).astype(np.float32)
    _save_frame_dict(path, data)
    return data


# ---------------------------------------------------------------- tracking
def track_sequence(seq, tracker, source=DEFAULT_SOURCE, split="full", max_frames=None, min_score=0.0,
                   homographies=None, embeddings=None, on_frame=None):
    """Corre el tracker sobre los frames del split y devuelve las filas de resultado
    [frame, id, x, y, w, h, score] (con split != full, frames renumerados desde 1).

    on_frame(frame, dets, outputs) se llama en cada frame (para dibujar); si devuelve False, para.
    """
    frames = frames_for_split(seq.num_frames, split)
    if max_frames:
        frames = frames[:max_frames]
    offset = frames[0] - 1 if split != "full" else 0

    rows = []
    for frame in frames:
        dets = seq.detections(frame, source=source, min_score=min_score)
        H = homographies.get(frame) if homographies is not None and frame != frames[0] else None
        emb = embeddings.get(frame) if embeddings is not None else None
        outputs = tracker.update(dets, H=H, embeddings=emb)
        xywh = xyxy_to_xywh(outputs[:, :4])
        for (x, y, w, h), (track_id, score) in zip(xywh, outputs[:, 4:]):
            rows.append((frame - offset, int(track_id), x, y, w, h, score))
        if on_frame is not None and on_frame(frame, dets, outputs) is False:
            break
    return rows


def write_mot_results(rows, path):
    """Formato MOTChallenge: frame,id,x,y,w,h,score,-1,-1,-1"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{f},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.4f},-1,-1,-1" for f, i, x, y, w, h, s in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
