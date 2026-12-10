"""Una trayectoria (track): su filtro de Kalman y su ciclo de vida.

Estados:
    NEW      recién creado desde una detección; aún no se reporta (puede ser un falso positivo)
    TRACKED  confirmado y asociado en el frame actual -> se reporta en la salida
    LOST     no se asoció en este frame; se sigue prediciendo con Kalman por si reaparece
    REMOVED  eliminado (NEW que no se confirmó, o LOST por más de max_lost frames)

Transiciones (en cada frame):
    NEW     --asociado-->      TRACKED
    NEW     --no asociado-->   REMOVED
    TRACKED --no asociado-->   LOST
    LOST    --asociado-->      TRACKED   (mismo id: así se recupera tras una oclusión)
    LOST    --> REMOVED        si lleva más de max_lost frames perdido (30 en el paper)

Parte 2 (opcionales):
    - apply_homography(H): compensación del movimiento de cámara antes de predecir.
    - feature: embedding de apariencia, promedio móvil exponencial de las detecciones asociadas.
"""

from enum import Enum

import numpy as np

from src.cmc.camera_motion import warp_state
from src.utils.boxes import xyah_to_xyxy, xyxy_to_xyah


class TrackState(Enum):
    NEW = "new"
    TRACKED = "tracked"
    LOST = "lost"
    REMOVED = "removed"


class Track:
    MIN_HEIGHT = 1.0      # px; evita alturas <= 0 al predecir durante oclusiones largas
    FEATURE_MOMENTUM = 0.9  # peso del embedding acumulado al incorporar uno nuevo

    def __init__(self, track_id, box_xyxy, score, frame, kalman, confirmed=False, feature=None):
        self.track_id = track_id
        self.kalman = kalman
        self.mean, self.cov = kalman.initiate(xyxy_to_xyah(box_xyxy))
        self.score = score
        self.state = TrackState.TRACKED if confirmed else TrackState.NEW
        self.start_frame = frame
        self.last_frame = frame      # último frame en que tuvo detección
        self.hits = 1                # número de detecciones asociadas
        self.feature = None
        if feature is not None:
            self._update_feature(feature)

    # ------------------------------------------------------------- Kalman
    def apply_homography(self, H):
        """Lleva el estado al sistema de coordenadas del frame nuevo (movimiento de cámara)."""
        self.mean, self.cov = warp_state(self.mean, self.cov, H)

    def predict(self):
        if self.state == TrackState.LOST:
            # Sin detecciones no hay información del cambio de tamaño: se congela la
            # velocidad del alto para que una oclusión larga no lo lleve a <= 0.
            self.mean[7] = 0.0
        self.mean, self.cov = self.kalman.predict(self.mean, self.cov)
        if self.mean[3] < self.MIN_HEIGHT:
            self.mean[3] = self.MIN_HEIGHT

    def update(self, box_xyxy, score, frame, feature=None):
        """Se le asoció una detección en este frame."""
        self.mean, self.cov = self.kalman.update(self.mean, self.cov, xyxy_to_xyah(box_xyxy))
        self.score = score
        self.last_frame = frame
        self.hits += 1
        self.state = TrackState.TRACKED  # vale para NEW (se confirma) y para LOST (se recupera)
        if feature is not None:
            self._update_feature(feature)

    def mark_missed(self, frame, max_lost):
        """No se le asoció ninguna detección en este frame."""
        if self.state == TrackState.NEW:
            self.state = TrackState.REMOVED
        elif self.state == TrackState.TRACKED:
            self.state = TrackState.LOST
        if self.state == TrackState.LOST and frame - self.last_frame > max_lost:
            self.state = TrackState.REMOVED

    # --------------------------------------------------------- apariencia
    def _update_feature(self, feature):
        feature = np.asarray(feature, dtype=float)
        if self.feature is None:
            self.feature = feature / np.linalg.norm(feature)
        else:
            m = self.FEATURE_MOMENTUM
            mixed = m * self.feature + (1 - m) * feature
            self.feature = mixed / np.linalg.norm(mixed)

    # ------------------------------------------------------------ consulta
    @property
    def box(self):
        """Caja actual (predicha o corregida) en xyxy."""
        return xyah_to_xyxy(self.mean[:4])

    @property
    def is_active(self):
        return self.state != TrackState.REMOVED

    def __repr__(self):
        return f"Track(id={self.track_id}, {self.state.value}, hits={self.hits})"
