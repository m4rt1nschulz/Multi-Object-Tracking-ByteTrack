"""BYTE (Zhang et al., 2022): asociación en dos etapas sobre SORT (implementación propia).

Única diferencia con SORT: en vez de descartar las detecciones de score bajo, las usa en una
segunda asociación para recuperar objetos ocluidos o borrosos (Algoritmo 1 del paper):

    D_high = detecciones con score > τ_high
    D_low  = detecciones con τ_low < score <= τ_high
    1ª asociación: todos los tracks (TRACKED, LOST y NEW) <-> D_high
                   (IoU; + apariencia si está activada)
    2ª asociación: tracks que sobraron y venían TRACKED   <-> D_low
                   (SOLO IoU: la apariencia de cajas ocluidas/borrosas no es confiable)
    D_low que sobra se descarta (se considera fondo); solo D_high sobrante crea tracks nuevos.

Decisión de diseño (el texto del paper es ambiguo: "remaining tracks"): por defecto la 2ª
asociación NO incluye tracks LOST ni NEW. Las detecciones bajas sirven para no perder a alguien
que se está ocluyendo en este momento; usadas para revivir un track perdido (cuya predicción ya
derivó) se enganchan a detecciones de fondo. En MOT17 half-val con YOLOX (experimento "detalles"
de scripts/experiments.py, pasos 1 y 2):
    incluyendo LOST: MOTA 73.7 (MOT17-02 cae a 34.6 con 3304 FP);  solo TRACKED: MOTA 77.2
(el experimento "segunda_asociacion" compara además el umbral de IoU de la 2ª asociación).
"""

import numpy as np

from src.tracker.matching import HungarianMatcher
from src.tracker.sort import SORTTracker
from src.tracker.track import TrackState


class BYTETracker(SORTTracker):
    def __init__(self, det_thresh=0.6, low_thresh=0.1, iou_threshold=0.2,
                 iou_threshold_low=0.5, second_assoc_lost=False, **kwargs):
        super().__init__(det_thresh=det_thresh, iou_threshold=iou_threshold, **kwargs)
        self.low_thresh = low_thresh  # τ_low (0.1)
        # Matcher de la 2ª asociación. A las detecciones bajas (menos confiables) se les exige más
        # superposición: IoU >= 0.5 (como el repo oficial; el paper no lo especifica).
        self.matcher_low = HungarianMatcher(iou_threshold_low)
        self.second_assoc_lost = second_assoc_lost
        self.last_used_low = np.empty((0, 5))  # detecciones bajas asociadas en el último frame

    def _associate(self, tracks, detections, embeddings):
        scores = detections[:, 4]
        high_idx = np.flatnonzero(scores > self.det_thresh)
        low_idx = np.flatnonzero((scores > self.low_thresh) & (scores <= self.det_thresh))

        # 1ª asociación: todos los tracks (incluidos LOST y NEW) con las detecciones altas
        remaining_tracks, unmatched_high = self._match_and_update(
            tracks, detections, high_idx, embeddings, self.matcher, self.use_appearance, self.fuse_score)

        # 2ª asociación: tracks que sobraron con las detecciones bajas (solo IoU).
        # Los tracks sobrantes aún tienen el estado del frame anterior (no se han actualizado).
        if self.second_assoc_lost:
            candidates, excluded = remaining_tracks, []
        else:
            candidates = [t for t in remaining_tracks if t.state == TrackState.TRACKED]
            excluded = [t for t in remaining_tracks if t.state != TrackState.TRACKED]
        # Las detecciones bajas que sobran se descartan: se consideran fondo.
        re_remaining_tracks, unmatched_low = self._match_and_update(
            candidates, detections, low_idx, embeddings, self.matcher_low, use_appearance=False)

        # Para análisis (Fig. 4 del paper): detecciones bajas que BYTE sí usó en este frame
        used = np.setdiff1d(np.arange(len(low_idx)), unmatched_low)
        self.last_used_low = detections[low_idx[used]]

        return re_remaining_tracks + excluded, high_idx[unmatched_high]
