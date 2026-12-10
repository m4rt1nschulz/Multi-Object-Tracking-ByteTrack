"""Filtro de Kalman lineal para seguir una bounding box (implementación propia).

Modelo de velocidad constante en el espacio de la imagen.

Estado (dimensión 8):
    x = [cx, cy, a, h, vcx, vcy, va, vh]
    (centro, razón de aspecto a = w/h, alto, y sus velocidades por frame)

Observación (dimensión 4):
    z = [cx, cy, a, h]   (la caja detectada, en formato xyah)

Ecuaciones del modelo:
    x_k = F x_{k-1} + w_k,   w_k ~ N(0, Q)     (transición: posición += velocidad * dt)
    z_k = H x_k     + v_k,   v_k ~ N(0, R)     (observamos solo la posición, no la velocidad)

    F = [[I4, dt*I4],        H = [I4, 0]
         [ 0,    I4]]

Ruido: las desviaciones estándar de posición, alto y velocidad se escalan con el alto h de la
caja, porque un error de "5 px" no significa lo mismo en un peatón lejano (h = 40 px) que en uno
cercano (h = 300 px). La razón de aspecto es adimensional, así que su ruido es constante.

El filtro no guarda estado: cada trayectoria guarda su propia (media, covarianza) y llama a
predict/update con ellas. Así un mismo objeto KalmanFilter sirve para todos los tracks.
"""

import numpy as np


class KalmanFilter:
    def __init__(
        self,
        dt=1.0,
        std_pos=0.05,          # ruido de proceso en posición/alto (fracción de h)
        std_vel=1 / 160,       # ruido de proceso en velocidad (fracción de h, por frame).
                               # Valor estándar de DeepSORT/ByteTrack. Un valor menor (0.0025, que
                               # se probó en la demo sintética para que la caja derivara menos en
                               # oclusiones) hace que el filtro reaccione tarde a cambios de
                               # velocidad: en MOT17 half-val subió los cambios de ID de 282 a 397.
        std_aspect=1e-2,       # ruido de proceso en a
        std_aspect_vel=1e-5,   # ruido de proceso en la velocidad de a (casi constante)
        std_meas=0.05,         # ruido de medición en posición/alto (fracción de h)
        std_meas_aspect=1e-1,  # ruido de medición en a (la razón de aspecto detectada es ruidosa)
        init_vel_factor=10.0,  # cuánto más incierta es la velocidad inicial (desconocida)
    ):
        self.ndim = 4
        self.std_pos = std_pos
        self.std_vel = std_vel
        self.std_aspect = std_aspect
        self.std_aspect_vel = std_aspect_vel
        self.std_meas = std_meas
        self.std_meas_aspect = std_meas_aspect
        self.init_vel_factor = init_vel_factor

        # Matriz de transición F (8x8): posición_k = posición_{k-1} + dt * velocidad_{k-1}
        self.F = np.eye(2 * self.ndim)
        self.F[: self.ndim, self.ndim:] = dt * np.eye(self.ndim)

        # Matriz de observación H (4x8): toma solo las 4 primeras componentes del estado
        self.H = np.hstack([np.eye(self.ndim), np.zeros((self.ndim, self.ndim))])

    # ------------------------------------------------------------------ ruido
    def _process_noise(self, h):
        """Q (8x8) diagonal, escalada por el alto actual h."""
        std = [
            self.std_pos * h, self.std_pos * h, self.std_aspect, self.std_pos * h,
            self.std_vel * h, self.std_vel * h, self.std_aspect_vel, self.std_vel * h,
        ]
        return np.diag(np.square(std))

    def _measurement_noise(self, h):
        """R (4x4) diagonal, escalada por el alto actual h."""
        std = [self.std_meas * h, self.std_meas * h, self.std_meas_aspect, self.std_meas * h]
        return np.diag(np.square(std))

    # ------------------------------------------------------------ operaciones
    def initiate(self, measurement):
        """Crea el estado de un track nuevo a partir de su primera detección (xyah).

        Posición = la detección; velocidad = 0 pero con mucha incertidumbre.
        """
        z = np.asarray(measurement, dtype=float)
        mean = np.concatenate([z, np.zeros(self.ndim)])

        h = z[3]
        k = self.init_vel_factor
        std = [
            self.std_meas * h, self.std_meas * h, self.std_meas_aspect, self.std_meas * h,
            k * self.std_vel * h, k * self.std_vel * h, k * self.std_aspect_vel, k * self.std_vel * h,
        ]
        cov = np.diag(np.square(std))
        return mean, cov

    def predict(self, mean, cov):
        """Paso de predicción:  x' = F x ,  P' = F P F^T + Q."""
        Q = self._process_noise(mean[3])
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + Q
        return mean, cov

    def update(self, mean, cov, measurement):
        """Paso de corrección con una detección z (xyah).

            y = z - H x                 (innovación: cuánto se equivocó la predicción)
            S = H P H^T + R             (covarianza de la innovación)
            K = P H^T S^-1              (ganancia de Kalman)
            x = x + K y
            P = (I - K H) P
        """
        z = np.asarray(measurement, dtype=float)
        R = self._measurement_noise(mean[3])

        y = z - self.H @ mean
        S = self.H @ cov @ self.H.T + R
        # K = P H^T S^-1. Se resuelve el sistema S K^T = H P en vez de invertir S
        # (más estable numéricamente). Vale porque P y S son simétricas.
        K = np.linalg.solve(S, self.H @ cov).T

        mean = mean + K @ y
        cov = (np.eye(len(mean)) - K @ self.H) @ cov
        cov = 0.5 * (cov + cov.T)  # forzar simetría ante errores de redondeo
        return mean, cov
