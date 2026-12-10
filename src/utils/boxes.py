"""Conversiones entre formatos de bounding boxes.

Formatos usados en el proyecto:
    xywh : [x_izq, y_sup, ancho, alto]   -> formato de los .txt de MOT17 (gt, det, YOLOX)
    xyxy : [x1, y1, x2, y2]              -> esquinas; cómodo para IoU y para dibujar
    xyah : [cx, cy, a, h]                -> centro, razón de aspecto a = w/h, alto;
                                            es la observación del filtro de Kalman

Todas las funciones aceptan una caja (shape (4,)) o un arreglo de cajas (shape (N, 4))
y devuelven un arreglo float nuevo con la misma forma.
"""

import numpy as np


def xywh_to_xyxy(boxes):
    b = np.asarray(boxes, dtype=float)
    out = b.copy()
    out[..., 2] = b[..., 0] + b[..., 2]  # x2 = x + w
    out[..., 3] = b[..., 1] + b[..., 3]  # y2 = y + h
    return out


def xyxy_to_xywh(boxes):
    b = np.asarray(boxes, dtype=float)
    out = b.copy()
    out[..., 2] = b[..., 2] - b[..., 0]  # w = x2 - x1
    out[..., 3] = b[..., 3] - b[..., 1]  # h = y2 - y1
    return out


def xyxy_to_xyah(boxes):
    b = np.asarray(boxes, dtype=float)
    w = b[..., 2] - b[..., 0]
    h = b[..., 3] - b[..., 1]
    out = np.empty_like(b)
    out[..., 0] = b[..., 0] + w / 2  # cx
    out[..., 1] = b[..., 1] + h / 2  # cy
    out[..., 2] = w / h              # a = w / h
    out[..., 3] = h
    return out


def xyah_to_xyxy(boxes):
    b = np.asarray(boxes, dtype=float)
    h = b[..., 3]
    w = b[..., 2] * h  # w = a * h
    out = np.empty_like(b)
    out[..., 0] = b[..., 0] - w / 2
    out[..., 1] = b[..., 1] - h / 2
    out[..., 2] = b[..., 0] + w / 2
    out[..., 3] = b[..., 1] + h / 2
    return out
