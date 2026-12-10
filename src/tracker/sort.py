"""SORT (Bewley et al., 2016): Kalman + IoU + húngaro, UNA sola asociación (implementación propia).

Es la línea base del paper: descarta todas las detecciones con score <= det_thresh.

Uso:
    tracker = SORTTracker()
    for frame in secuencia:
        salida = tracker.update(detecciones)   # detecciones: (N, 5) [x1, y1, x2, y2, score]
        # salida: (K, 6) [x1, y1, x2, y2, track_id, score] de los tracks TRACKED

Extensiones de la Parte 2 (opcionales, apagadas por defecto):
    update(detecciones, H=H)                  compensación de movimiento de cámara (homografía
                                              del frame anterior al actual)
    update(detecciones, embeddings=E)         apariencia en la (1ª) asociación; E: (N, D),
                                              alineado fila a fila con las detecciones.
                                              Requiere crear el tracker con use_appearance=True.
"""

import numpy as np

from src.tracker.kalman_filter import KalmanFilter
from src.tracker.matching import HungarianMatcher
from src.tracker.track import Track, TrackState


class SORTTracker:
    def __init__(self, det_thresh=0.6, iou_threshold=0.2, max_lost=30, new_track_thresh=None,
                 kalman=None, use_appearance=False, appearance_weight=0.5, appearance_threshold=None,
                 fuse_score=False):
        self.det_thresh = det_thresh          # τ_high del paper (0.6)
        self.max_lost = max_lost              # frames que se mantiene un track perdido (30)
        # Score mínimo para CREAR un track nuevo: τ_high + 0.1 (como el repo oficial). Una
        # detección de 0.65 puede continuar un track pero no iniciar uno. En MOT17 half-val baja
        # los falsos positivos de BYTE de 3073 a 2650 y los cambios de identidad de 259 a 235
        # (experimento "detalles", pasos 3 -> 4).
        self.new_track_thresh = det_thresh + 0.1 if new_track_thresh is None else new_track_thresh
        self.use_appearance = use_appearance
        self.fuse_score = fuse_score          # ponderar IoU por score en la 1ª asociación
        self.matcher = HungarianMatcher(iou_threshold, appearance_weight, appearance_threshold)
        self.kalman = kalman or KalmanFilter()
        self.tracks = []
        self.frame = 0
        self._next_id = 1
        # Qué pasó en cada asociación del último frame (1 en SORT, 2 en BYTE). Solo para visualizar
        # (scripts/plot_matching_example.py --mode tracker); no se usa en el tracking.
        self.last_associations = []

    # ------------------------------------------------------------------ API
    def update(self, detections, H=None, embeddings=None):
        detections = np.asarray(detections, dtype=float).reshape(-1, 5)
        if embeddings is not None:
            # (N, D), una fila por detección; atleast_2d también acepta N = 0 (frame sin detecciones)
            embeddings = np.atleast_2d(np.asarray(embeddings, dtype=float))
            if len(embeddings) != len(detections):
                raise ValueError(f"{len(embeddings)} embeddings para {len(detections)} detecciones")
        # Cajas degeneradas (ancho o alto <= 0) se ignoran: con alto 0 la razón de aspecto w/h del
        # Kalman sería infinita. En MOT17 no hay ninguna; es una protección para videos nuevos.
        valid = (detections[:, 2] > detections[:, 0]) & (detections[:, 3] > detections[:, 1])
        if not valid.all():
            detections = detections[valid]
            embeddings = embeddings[valid] if embeddings is not None else None
        self.frame += 1
        self.last_associations = []

        # 0. (Parte 2) Compensar el movimiento de cámara: estados al sistema del frame actual
        if H is not None:
            for track in self.tracks:
                track.apply_homography(H)

        # 1. Predecir con Kalman la posición de todos los tracks vivos en este frame
        for track in self.tracks:
            track.predict()

        # 2. Asociar (SORT: una etapa; BYTE sobreescribe este método con dos etapas)
        unmatched_tracks, new_track_idx = self._associate(self.tracks, detections, embeddings)

        # 3. Tracks sin detección: NEW -> REMOVED, TRACKED -> LOST, LOST viejo -> REMOVED
        for track in unmatched_tracks:
            track.mark_missed(self.frame, self.max_lost)

        # 4. Crear tracks nuevos con las detecciones altas que quedaron sin asociar
        for j in new_track_idx:
            if detections[j, 4] >= self.new_track_thresh:
                self._start_track(detections[j], None if embeddings is None else embeddings[j])

        self.tracks = [t for t in self.tracks if t.is_active]
        return self._output()

    def reset(self):
        self.tracks, self.frame, self._next_id = [], 0, 1

    # ----------------------------------------------------------- internos
    def _associate(self, tracks, detections, embeddings):
        """Una asociación: todos los tracks contra las detecciones con score > det_thresh.

        Devuelve (tracks sin asociar, índices de detecciones candidatas a track nuevo).
        """
        high_idx = np.flatnonzero(detections[:, 4] > self.det_thresh)
        unmatched_tracks, unmatched = self._match_and_update(
            tracks, detections, high_idx, embeddings, self.matcher, self.use_appearance, self.fuse_score)
        return unmatched_tracks, high_idx[unmatched]

    def _match_and_update(self, tracks, detections, det_idx, embeddings, matcher, use_appearance,
                          fuse_score=False):
        """Empareja tracks con detecciones[det_idx], actualiza los asociados y devuelve
        (tracks sobrantes, posiciones dentro de det_idx de las detecciones sobrantes)."""
        dets = detections[det_idx]
        track_boxes = np.array([t.box for t in tracks]).reshape(-1, 4)
        det_feats = embeddings[det_idx] if embeddings is not None else None

        # (ojo: all() de una lista vacía es True, por eso se exige que haya tracks)
        if (use_appearance and det_feats is not None and len(tracks) > 0
                and all(t.feature is not None for t in tracks)):
            track_feats = np.array([t.feature for t in tracks]).reshape(len(tracks), -1)
            matches, unmatched_t, unmatched_d = matcher.match(track_boxes, dets[:, :4],
                                                              track_feats, det_feats)
        else:
            scores = dets[:, 4] if fuse_score else None
            matches, unmatched_t, unmatched_d = matcher.match(track_boxes, dets[:, :4], det_scores=scores)

        # Registro para visualizar (antes de actualizar: las cajas son las PREDICHAS por el Kalman
        # y los estados son los del frame anterior)
        self.last_associations.append({
            "track_ids": [t.track_id for t in tracks],
            "track_states": [t.state for t in tracks],
            "track_boxes": track_boxes.copy(),
            "detections": dets.copy(),
            "matches": np.asarray(matches, dtype=int).reshape(-1, 2).copy(),
            "unmatched_tracks": list(unmatched_t),
            "unmatched_dets": list(unmatched_d),
        })

        for i, j in matches:
            feat = det_feats[j] if det_feats is not None else None
            tracks[i].update(dets[j, :4], dets[j, 4], self.frame, feat)
        return [tracks[i] for i in unmatched_t], np.asarray(unmatched_d, dtype=int)

    def _start_track(self, det, feature=None):
        # En el primer frame no hay historia: los tracks se confirman de inmediato.
        # Después, un track nuevo debe asociarse en el frame siguiente para confirmarse.
        track = Track(self._next_id, det[:4], det[4], self.frame, self.kalman,
                      confirmed=(self.frame == 1), feature=feature)
        self._next_id += 1
        self.tracks.append(track)

    def _output(self):
        rows = [[*t.box, t.track_id, t.score] for t in self.tracks if t.state == TrackState.TRACKED]
        return np.array(rows, dtype=float).reshape(-1, 6)
