"""Verificación de qué está detectando el detector, usando todas las clases anotadas en el GT de MOT17.

El GT de MOT17 no solo anota peatones: también autos, bicicletas, motos, reflejos, oclusores, etc.
Cada detección se empareja con la caja del GT (de cualquier clase) con mayor IoU; si ese IoU es
>= 0.5, la detección "es" de esa clase. Así se mide si el detector confunde otros objetos con
personas (muchas redes se entrenan en COCO con ~80 clases).
"""

import numpy as np

from src.tracker.matching import iou_matrix

MOT17_CLASSES = {
    1: "peatón", 2: "persona en vehículo", 3: "auto", 4: "bicicleta", 5: "moto",
    6: "vehículo no motorizado", 7: "persona estática", 8: "distractor (persona)",
    9: "oclusor", 10: "oclusor en el suelo", 11: "oclusor completo", 12: "reflejo",
}
PERSON_CLASSES = {1, 2, 7, 8}


def classify_detections(dets_xyxy, gt_rows, iou_threshold=0.5):
    """Clase del GT que corresponde a cada detección.

    dets_xyxy: (N, 4); gt_rows: (M, >=8) filas crudas del gt.txt ya convertidas a xyxy en las
    columnas 2:6 y con la clase en la columna 7. Devuelve (N,) con la clase (0 = sin GT, posible
    falso positivo) y (N,) con el IoU de ese emparejamiento.
    """
    dets = np.asarray(dets_xyxy, dtype=float).reshape(-1, 4)
    classes = np.zeros(len(dets), dtype=int)
    best_iou = np.zeros(len(dets))
    if len(dets) == 0 or np.size(gt_rows) == 0:
        return classes, best_iou
    gt = np.asarray(gt_rows, dtype=float)              # (M, >= 8)
    iou = iou_matrix(dets, gt[:, 2:6])
    best = iou.argmax(axis=1)
    best_iou = iou[np.arange(len(dets)), best]
    hit = best_iou >= iou_threshold
    classes[hit] = gt[best[hit], 7].astype(int)
    return classes, best_iou
