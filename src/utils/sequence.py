"""Clase lectora de una secuencia MOT17 (imágenes + ground truth + detecciones).

Estructura esperada (una carpeta por secuencia; la crea scripts/reorganize_mot17.py):

    data/MOT17/secuencias/MOT17-04/
    ├── img1/000001.jpg ...
    ├── gt/gt.txt
    ├── seqinfo.ini
    └── det/
        ├── yolox_ablation.txt  (YOLOX, pesos de ablation: protocolo principal, notebook 03)
        ├── yolox.txt           (solo MOT17-04; pesos x_mot17, que vieron la mitad de validación)
        ├── frcnn.txt           (detecciones públicas de MOT17)
        ├── dpm.txt
        └── sdp.txt

Las imágenes y el GT son los mismos para todos los detectores; lo único que cambia es el archivo
de detecciones, que se elige con el argumento `source` (por defecto, yolox_ablation).
"""

from pathlib import Path

import cv2
import numpy as np

from src.utils.mot_io import load_detections, load_gt, read_seqinfo

DEFAULT_SOURCE = "yolox_ablation"  # detecciones del protocolo principal (sin fuga de datos)


class MOTSequence:
    def __init__(self, seq_dir):
        self.seq_dir = Path(seq_dir)
        self.info = read_seqinfo(self.seq_dir)
        self.name = self.seq_dir.name
        self._detections = {}  # caché: source -> {frame: (N, 5)}
        self._gt = None

    # --------------------------------------------------------------- frames
    @property
    def num_frames(self):
        return self.info["seq_length"]

    @property
    def frames(self):
        return range(1, self.num_frames + 1)

    def image_path(self, frame):
        return self.info["img_dir"] / f"{frame:06d}{self.info['img_ext']}"

    def image(self, frame):
        img = cv2.imread(str(self.image_path(frame)))
        if img is None:
            raise FileNotFoundError(self.image_path(frame))
        return img

    # ---------------------------------------------------------- detecciones
    def detection_sources(self):
        """Detectores disponibles (nombres de los archivos en det/)."""
        return sorted(p.stem for p in (self.seq_dir / "det").glob("*.txt"))

    def all_detections(self, source=DEFAULT_SOURCE):
        """Dict {frame: (N, 5) [x1, y1, x2, y2, score]} de un detector (se lee una sola vez)."""
        if source not in self._detections:
            path = self.seq_dir / "det" / f"{source}.txt"
            if not path.exists():
                raise FileNotFoundError(f"{path} (disponibles: {self.detection_sources()})")
            self._detections[source] = load_detections(path)
        return self._detections[source]

    def detections(self, frame, source=DEFAULT_SOURCE, min_score=0.0):
        """Detecciones de un frame: (N, 5) [x1, y1, x2, y2, score]; (0, 5) si no hay."""
        dets = self.all_detections(source).get(frame, np.empty((0, 5)))
        return dets[dets[:, 4] >= min_score]

    # ------------------------------------------------------------------- GT
    def gt(self, frame):
        """Peatones del GT en un frame: (N, 6) [x1, y1, x2, y2, id, visibility]."""
        if self._gt is None:
            self._gt = load_gt(self.seq_dir / "gt" / "gt.txt")
        return self._gt.get(frame, np.empty((0, 6)))

    def __repr__(self):
        return f"MOTSequence({self.name}, {self.num_frames} frames, det={self.detection_sources()})"
