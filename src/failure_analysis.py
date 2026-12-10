"""Detección de cambios de identidad (ID switches) para analizar casos de falla (Parte 3, propio).

En cada frame se emparejan las cajas del GT con las del tracker (húngaro sobre IoU >= 0.5, con
la regla de continuidad de CLEAR-MOT: un emparejamiento previo se mantiene mientras su IoU siga
sobre el umbral). Para cada persona del GT se recuerda el id del tracker con el que
se emparejó por última vez; si en un frame posterior se empareja con OTRO id, hay un cambio de
identidad. También se registra si entre ambos frames la persona quedó sin emparejar (hueco),
lo que suele indicar una oclusión.

Es una aproximación a la métrica IDSW de TrackEval (que además ignora clases distractoras), útil
para encontrar y mirar los casos, no para reportar el número.
"""

from dataclasses import dataclass

import numpy as np

from src.tracker.matching import HungarianMatcher, iou_matrix

CONTINUITY_BONUS = 10.0  # mayor que cualquier diferencia de costo posible (1 - IoU está en [0, 1])


@dataclass
class IdSwitch:
    frame: int          # frame donde aparece el id nuevo
    gt_id: int
    old_track_id: int
    new_track_id: int
    last_frame_old: int  # último frame en que estuvo emparejada con el id viejo
    gap: int             # frames sin emparejar entre ambos (0 = cambio "directo")


def find_id_switches(gt_by_frame, tracks_by_frame, iou_threshold=0.5):
    """gt_by_frame: {frame: (N, >=5) [x1,y1,x2,y2,gt_id,...]}; tracks_by_frame: {frame: (K, >=5)
    [x1,y1,x2,y2,track_id,...]}. Devuelve la lista de IdSwitch ordenada por frame."""
    last_match = {}   # gt_id -> (track_id, frame)
    switches = []
    for frame in sorted(gt_by_frame):
        gt = gt_by_frame[frame]
        tr = tracks_by_frame.get(frame, np.empty((0, 6)))
        iou = iou_matrix(gt[:, :4], tr[:, :4])
        # Regla de continuidad de CLEAR-MOT: si el par (persona, track) ya estaba emparejado y
        # sigue con IoU >= umbral, se mantiene aunque otro track se superponga un poco más.
        # Se implementa con un gran descuento en el costo de los pares que continúan.
        continues = np.array([[last_match.get(int(g), (None,))[0] == int(t) for t in tr[:, 4]]
                              for g in gt[:, 4]], dtype=bool).reshape(iou.shape)
        cost = (1.0 - iou) - CONTINUITY_BONUS * continues
        matches, _, _ = HungarianMatcher.match_from_cost(cost, iou >= iou_threshold)
        for i, j in matches:
            gt_id, track_id = int(gt[i, 4]), int(tr[j, 4])
            if gt_id in last_match and last_match[gt_id][0] != track_id:
                old_id, old_frame = last_match[gt_id]
                switches.append(IdSwitch(frame, gt_id, old_id, track_id, old_frame, frame - old_frame - 1))
            last_match[gt_id] = (track_id, frame)
    return switches


def results_to_frame_dict(rows):
    """Filas MOT [frame, id, x, y, w, h, score, ...] -> {frame: (K, 6) [x1, y1, x2, y2, id, score]}."""
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    out = {}
    if rows.size == 0:
        return out
    for frame in np.unique(rows[:, 0]).astype(int):
        r = rows[rows[:, 0] == frame]
        out[int(frame)] = np.column_stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5],
                                           r[:, 1], r[:, 6]])
    return out
