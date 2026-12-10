"""Asociación entre tracks y detecciones: IoU + algoritmo húngaro.

El algoritmo húngaro lo resuelve scipy (`linear_sum_assignment`). Luego, construye la 
matriz de costo y filtra los pares no válidos, porque scipy siempre empareja min(N, M) 
pares, aunque un par no se superponga en absoluto.

Costos usados:
    solo movimiento (paper):  costo = 1 - IoU,                       válido si IoU >= umbral
    con apariencia (Parte 2): costo = w (1 - IoU) + (1 - w) d_cos,   válido si IoU >= umbral
                              (y d_cos <= umbral de apariencia, si se define)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

INVALID_COST = 1e6  # costo de los pares prohibidos: el húngaro solo los usa si no queda otra


def iou_matrix(boxes_a, boxes_b):
    """IoU entre cada caja de A (N, 4) y cada caja de B (M, 4), en formato xyxy -> (N, M)."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    # Esquinas de la intersección: con broadcasting, a[:, None] (N,1) contra b[None, :] (1,M)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)  # 0 si no se tocan

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    iou = np.zeros_like(inter)
    np.divide(inter, union, out=iou, where=union > 0)  # evita dividir por 0 (cajas de área 0)
    return iou


def cosine_distance(features_a, features_b):
    """1 - similitud coseno entre embeddings (N, D) y (M, D) ya normalizados (norma 1) -> (N, M)."""
    a = np.asarray(features_a, dtype=float)
    b = np.asarray(features_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return np.clip(1.0 - a @ b.T, 0.0, 2.0)


class HungarianMatcher:
    """Empareja tracks con detecciones minimizando el costo total.

    Todos los métodos devuelven:
        matches          : arreglo (K, 2) de pares (índice_track, índice_detección)
        unmatched_tracks : lista de índices de tracks sin pareja
        unmatched_dets   : lista de índices de detecciones sin pareja
    """

    def __init__(self, iou_threshold=0.2, appearance_weight=0.5, appearance_threshold=None):
        self.iou_threshold = iou_threshold            # el paper rechaza pares con IoU < 0.2
        self.appearance_weight = appearance_weight    # w: peso del IoU al combinar con apariencia
        self.appearance_threshold = appearance_threshold

    # --------------------------------------------------------------- entradas
    def match(self, track_boxes, det_boxes, track_features=None, det_features=None, det_scores=None):
        """Asociación por IoU; si se entregan embeddings, combina IoU y apariencia.

        det_scores (opcional): pondera el IoU por el score de cada detección para ORDENAR las
        preferencias (costo = 1 - IoU * score), manteniendo el mismo filtro IoU >= umbral.
        Así, entre dos detecciones con IoU parecido, se prefiere la más confiable.
        """
        iou = iou_matrix(track_boxes, det_boxes)
        if det_scores is not None and (track_features is None or det_features is None):
            fused = iou * np.asarray(det_scores, dtype=float)[None, :]
            return self.match_from_cost(1.0 - fused, iou >= self.iou_threshold)
        if track_features is None or det_features is None:
            return self.match_from_iou(iou)
        app = cosine_distance(track_features, det_features)
        w = self.appearance_weight
        cost = w * (1.0 - iou) + (1.0 - w) * app
        valid = iou >= self.iou_threshold
        if self.appearance_threshold is not None:
            valid &= app <= self.appearance_threshold
        return self.match_from_cost(cost, valid)

    def match_from_iou(self, iou):
        return self.match_from_cost(1.0 - iou, iou >= self.iou_threshold)

    # ------------------------------------------------------------------ núcleo
    @staticmethod
    def match_from_cost(cost, valid):
        """Húngaro sobre `cost` (N, M); solo se aceptan los pares con valid[i, j] = True."""
        n_tracks, n_dets = cost.shape
        if n_tracks == 0 or n_dets == 0:
            return np.empty((0, 2), dtype=int), list(range(n_tracks)), list(range(n_dets))

        # Los pares no válidos reciben un costo enorme para que el húngaro los evite
        rows, cols = linear_sum_assignment(np.where(valid, cost, INVALID_COST))

        # ... y si igual los asignó (no había alternativa), se descartan
        keep = valid[rows, cols]
        matches = np.column_stack([rows[keep], cols[keep]]).astype(int)

        unmatched_tracks = sorted(set(range(n_tracks)) - set(matches[:, 0].tolist()))
        unmatched_dets = sorted(set(range(n_dets)) - set(matches[:, 1].tolist()))
        return matches, unmatched_tracks, unmatched_dets
