"""Compensación del movimiento de cámara (CMC) con una homografía entre frames (Parte 2, propio).

Problema: el filtro de Kalman predice en coordenadas de la imagen. Si la cámara se mueve (MOT17-05,
10, 11 y 13), todo el fondo se desplaza y la predicción de cada track queda corrida respecto de
dónde aparece la persona en el frame nuevo -> el IoU baja y se pierden asociaciones.

Solución:
  1. Estimar la homografía H que lleva el frame t-1 al frame t usando puntos del FONDO:
     ORB (puntos característicos) + emparejamiento + RANSAC (descarta emparejamientos erróneos y
     los puntos sobre personas, que se mueven distinto que la cámara). Se enmascaran además las
     cajas detectadas para no tomar puntos sobre personas.
  2. Antes de predecir, transformar el estado de Kalman de cada track con H (warp_state).
"""

import cv2
import numpy as np

from src.utils.sequence import DEFAULT_SOURCE


class CameraMotionEstimator:
    def __init__(self, downscale=2.0, n_features=1500, ransac_thresh=3.0, min_matches=15):
        self.downscale = downscale              # se trabaja a menor resolución (más rápido)
        self.ransac_thresh = ransac_thresh      # px (en la imagen reducida)
        self.min_matches = min_matches
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev = None                       # (puntos, descriptores) del frame anterior
        # Puntos emparejados de la última estimación (solo para visualizar, scripts/plot_cmc_example.py):
        # {"src": (M,2), "dst": (M,2) en píxeles originales, "inliers": (M,) bool} o None
        self.last_match = None

    def reset(self):
        self._prev = None

    def estimate(self, img_bgr, boxes_to_ignore=None):
        """Homografía 3x3 (en píxeles de la imagen original) del frame anterior al actual.

        Devuelve la identidad en el primer frame o si no hay suficientes puntos confiables.
        """
        self.last_match = None
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=1 / self.downscale, fy=1 / self.downscale,
                           interpolation=cv2.INTER_AREA)

        mask = np.full(small.shape, 255, dtype=np.uint8)
        if boxes_to_ignore is not None:
            for x1, y1, x2, y2 in np.asarray(boxes_to_ignore).reshape(-1, 4) / self.downscale:
                mask[max(int(y1), 0):max(int(y2), 0), max(int(x1), 0):max(int(x2), 0)] = 0

        keypoints, descriptors = self.orb.detectAndCompute(small, mask)
        prev, self._prev = self._prev, (keypoints, descriptors)
        if prev is None or descriptors is None or prev[1] is None:
            return np.eye(3)

        matches = self.matcher.match(prev[1], descriptors)
        if len(matches) < self.min_matches:
            return np.eye(3)
        src = np.float32([prev[0][m.queryIdx].pt for m in matches])
        dst = np.float32([keypoints[m.trainIdx].pt for m in matches])
        H_small, inliers = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thresh)
        if inliers is not None:
            self.last_match = {"src": src * self.downscale, "dst": dst * self.downscale,
                               "inliers": inliers.ravel().astype(bool)}
        if H_small is None or inliers.sum() < self.min_matches:
            return np.eye(3)

        # H se estimó en la imagen reducida: p_small = S p  ->  H = S^-1 H_small S
        S = np.diag([1 / self.downscale, 1 / self.downscale, 1.0])
        return np.linalg.inv(S) @ H_small @ S


def homography_jacobian(H, x, y):
    """Derivada (2x2) de la homografía en el punto (x, y): aproximación lineal local de H."""
    p = H @ np.array([x, y, 1.0])
    w = p[2]
    return np.array([
        [(H[0, 0] * w - p[0] * H[2, 0]) / w**2, (H[0, 1] * w - p[0] * H[2, 1]) / w**2],
        [(H[1, 0] * w - p[1] * H[2, 0]) / w**2, (H[1, 1] * w - p[1] * H[2, 1]) / w**2],
    ])


def warp_state(mean, cov, H):
    """Lleva el estado de Kalman [cx, cy, a, h, vcx, vcy, va, vh] al sistema de coordenadas del
    frame nuevo según la homografía H.

    - El centro se transforma exactamente con H.
    - Velocidades, alto y covarianza se transforman con la aproximación lineal local J de H
      (en el centro de la caja); la escala local s = sqrt(|det J|) afecta al alto.
    - La razón de aspecto a no cambia (la cámara no deforma a la persona en un frame).
    """
    cx, cy = mean[0], mean[1]
    p = H @ np.array([cx, cy, 1.0])
    J = homography_jacobian(H, cx, cy)
    s = np.sqrt(abs(np.linalg.det(J)))

    T = np.zeros((8, 8))
    T[0:2, 0:2] = J     # posición (solo se usa para la covarianza; la media usa H exacta)
    T[2, 2] = 1.0       # a
    T[3, 3] = s         # h
    T[4:6, 4:6] = J     # velocidad del centro
    T[6, 6] = 1.0       # va
    T[7, 7] = s         # vh

    new_mean = T @ mean
    new_mean[0:2] = p[:2] / p[2]
    new_cov = T @ cov @ T.T
    return new_mean, new_cov


def compute_homographies(seq, frames, source=DEFAULT_SOURCE, min_score=0.3, estimator=None):
    """Homografías de toda una lista de frames: dict {frame: H (frame-1 -> frame)}."""
    estimator = estimator or CameraMotionEstimator()
    estimator.reset()
    homographies = {}
    for frame in frames:
        boxes = seq.detections(frame, source=source, min_score=min_score)[:, :4]
        homographies[frame] = estimator.estimate(seq.image(frame), boxes)
    return homographies
