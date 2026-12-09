"""Lectura de archivos de MOT17 (gt.txt, det.txt, detecciones YOLOX propias y seqinfo.ini).

Columnas comunes de los .txt (CSV sin encabezado, píxeles, frames desde 1):
    0 frame, 1 id, 2 bb_left, 3 bb_top, 4 bb_width, 5 bb_height, 6 conf/score, ...
    gt.txt agrega: 7 class, 8 visibility   (conf = 0 marca cajas que se ignoran)
    det.txt tiene 7 columnas; las detecciones YOLOX propias tienen 10 (id = -1).
"""

import configparser
from pathlib import Path

import numpy as np

from src.utils.boxes import xywh_to_xyxy


def read_mot_file(path):
    """Lee un .txt formato MOT como arreglo float (N, n_columnas)."""
    return np.loadtxt(path, delimiter=",", ndmin=2)


def load_detections(path, min_score=0.0):
    """Carga detecciones como dict {frame: arreglo (N, 5) [x1, y1, x2, y2, score]}.

    Los frames sin detecciones (o sin ninguna sobre min_score) no aparecen en el dict:
    usar dets.get(frame, np.empty((0, 5))).
    """
    data = read_mot_file(path)
    frames = data[:, 0].astype(int)
    boxes = xywh_to_xyxy(data[:, 2:6])
    scores = data[:, 6]

    detections = {}
    for frame in np.unique(frames):
        mask = (frames == frame) & (scores >= min_score)
        if mask.any():
            detections[int(frame)] = np.column_stack([boxes[mask], scores[mask]])
    return detections


def load_gt(path, pedestrians_only=True):
    """Carga el ground truth como dict {frame: arreglo (N, 6) [x1, y1, x2, y2, id, visibility]}.

    Con pedestrians_only=True se dejan solo peatones (class == 1) no ignorados (conf == 1).
    Ojo: para evaluar con TrackEval se entrega el gt.txt crudo; esto es para visualizar/depurar.
    """
    data = read_mot_file(path)
    if pedestrians_only:
        data = data[(data[:, 6] == 1) & (data[:, 7] == 1)]

    frames = data[:, 0].astype(int)
    boxes = xywh_to_xyxy(data[:, 2:6])
    ids = data[:, 1]
    visibility = data[:, 8]

    gt = {}
    for frame in np.unique(frames):
        mask = frames == frame
        gt[int(frame)] = np.column_stack([boxes[mask], ids[mask], visibility[mask]])
    return gt


def read_seqinfo(seq_dir):
    """Lee seqinfo.ini de una secuencia MOT17 y devuelve un dict con tipos correctos."""
    seq_dir = Path(seq_dir)
    parser = configparser.ConfigParser()
    if not parser.read(seq_dir / "seqinfo.ini"):   # read() devuelve la lista de archivos leídos
        raise FileNotFoundError(f"No existe {seq_dir / 'seqinfo.ini'}: ¿se descargó y reorganizó MOT17? "
                                f"(ver la sección Datos del README)")
    s = parser["Sequence"]
    return {
        "name": s["name"],
        "img_dir": seq_dir / s["imDir"],
        "frame_rate": int(s["frameRate"]),
        "seq_length": int(s["seqLength"]),
        "width": int(s["imWidth"]),
        "height": int(s["imHeight"]),
        "img_ext": s["imExt"],
    }
