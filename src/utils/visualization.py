"""Dibujo de cajas sobre imágenes con OpenCV (GT, detecciones, tracks y matches).

Todas las funciones de dibujo modifican la imagen que reciben (como OpenCV); usar img.copy()
antes si se quiere conservar la original. Colores en BGR (convención de OpenCV).
"""

import colorsys

import cv2
import numpy as np

VERDE = (0, 255, 0)
ROJO = (0, 0, 255)
GRIS = (160, 160, 160)
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)
AMARILLO = (0, 220, 255)


class Visualizer:
    def __init__(self, thickness=2, font_scale=0.6):
        self.thickness = thickness
        self.font_scale = font_scale

    @classmethod
    def for_display(cls, scale, box_px=4, font=0.6):
        """Visualizer para dibujar sobre la imagen a tamaño completo que después se mostrará
        reducida por `scale` (p. ej. 0.45): así las cajas miden ~box_px píxeles y el texto se ve
        con tamaño ~font EN PANTALLA, sin importar la reducción."""
        return cls(thickness=max(1, round(box_px / scale)), font_scale=font / scale)

    # ---------------------------------------------------------------- colores
    @staticmethod
    def color_for_id(track_id):
        """Color fijo y distinguible para cada id (el mismo id siempre tiene el mismo color).

        Se recorre el círculo de matices con el ángulo áureo, así ids consecutivos quedan lejos.
        """
        hue = (int(track_id) * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        return int(b * 255), int(g * 255), int(r * 255)

    # ----------------------------------------------------------------- formas
    def draw_box(self, img, box, color, label=None, dashed=False, thickness=None):
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        t = thickness or self.thickness
        if dashed:
            self._dashed_rectangle(img, (x1, y1), (x2, y2), color, t)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        if label is not None:
            self.draw_label(img, str(label), (x1, y1), color)
        return img

    def draw_label(self, img, text, corner, color):
        """Texto con fondo de color sobre la esquina superior izquierda de una caja.

        El grosor del texto crece con el tamaño de letra (si no, una letra grande queda de trazo
        finísimo y se pierde al reducir la imagen)."""
        text_t = max(1, round(1.5 * self.font_scale))
        pad = max(2, round(3 * self.font_scale))
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, text_t)
        x, y = corner
        y_top = max(y - h - base - 2 * pad, 0)
        cv2.rectangle(img, (x, y_top), (x + w + 2 * pad, y_top + h + base + 2 * pad), color, -1)
        cv2.putText(img, text, (x + pad, y_top + h + pad), cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale, NEGRO, text_t, cv2.LINE_AA)

    def draw_line(self, img, p1, p2, color, thickness=None):
        p1 = tuple(int(round(v)) for v in p1)
        p2 = tuple(int(round(v)) for v in p2)
        cv2.line(img, p1, p2, color, thickness or self.thickness, cv2.LINE_AA)

    def draw_text_lines(self, img, lines, origin=(15, 30), color=BLANCO):
        """Varias líneas de texto con borde negro (legibles sobre cualquier fondo).

        El texto y su borde se dibujan con grosor >= 2: con grosor 1 OpenCV separa menos las letras
        que con grosor 2+, y el borde negro sobresalía al final del texto (un "eco" oscuro).
        """
        x, y = origin
        step = int(40 * self.font_scale) + 8
        for i, line in enumerate(lines):
            pos = (x, y + i * step)
            cv2.putText(img, line, pos, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, NEGRO, 5, cv2.LINE_AA)
            cv2.putText(img, line, pos, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, color, 2, cv2.LINE_AA)
        return img

    @staticmethod
    def _dashed_rectangle(img, p1, p2, color, thickness, dash=10):
        (x1, y1), (x2, y2) = p1, p2
        for x in range(x1, x2, 2 * dash):
            cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
            cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
        for y in range(y1, y2, 2 * dash):
            cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
            cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)

    # ------------------------------------------------------- conjuntos de cajas
    def draw_detections(self, img, detections, color=ROJO, show_score=True, dashed=False, thickness=None):
        """detections: (N, 5) [x1, y1, x2, y2, score]."""
        for det in detections:
            label = f"{det[4]:.2f}" if show_score else None
            self.draw_box(img, det, color, label=label, dashed=dashed, thickness=thickness)
        return img

    def draw_gt(self, img, gt, color=VERDE, show_id=True):
        """gt: (N, 6) [x1, y1, x2, y2, id, visibility]."""
        for row in gt:
            self.draw_box(img, row, color, label=int(row[4]) if show_id else None)
        return img

    def draw_tracks(self, img, tracks):
        """tracks: (K, 6) [x1, y1, x2, y2, track_id, score]; un color por id."""
        for row in tracks:
            track_id = int(row[4])
            self.draw_box(img, row, self.color_for_id(track_id), label=f"id {track_id}")
        return img

    def draw_matches(self, img, track_boxes, det_boxes, matches, unmatched_tracks, unmatched_dets,
                     ious=None):
        """Resultado de una asociación:
            - par asociado: track (continuo) y detección (punteada) del MISMO color + línea entre centros
            - track sin pareja: gris continuo
            - detección sin pareja: roja punteada
        """
        for k, (i, j) in enumerate(matches):
            color = self.color_for_id(k + 1)
            self.draw_box(img, track_boxes[i], color, label=f"T{i}")
            self.draw_box(img, det_boxes[j], color, dashed=True)
            self.draw_line(img, _center(track_boxes[i]), _center(det_boxes[j]), color, 1)
            if ious is not None:
                # etiqueta bajo la caja de la detección, para no tapar las cajas vecinas
                x1, y2 = int(det_boxes[j][0]), int(det_boxes[j][3])
                self.draw_text_lines(img, [f"IoU {ious[i, j]:.2f}"], origin=(x1, y2 + 22 + 22 * (k % 2)),
                                     color=color)
        for i in unmatched_tracks:
            self.draw_box(img, track_boxes[i], GRIS, label=f"T{i} sin det.")
        for j in unmatched_dets:
            self.draw_box(img, det_boxes[j], ROJO, label=f"D{j} nueva", dashed=True)
        return img

    # ------------------------------------------------------------ mostrar/guardar
    @staticmethod
    def resize(img, scale):
        if scale == 1.0:
            return img
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    @staticmethod
    def show(img, window="visualizacion", delay=0):
        """Muestra la imagen y devuelve la tecla presionada (delay=0 espera una tecla)."""
        cv2.imshow(window, img)
        return cv2.waitKey(delay) & 0xFF

    @staticmethod
    def save(img, path):
        cv2.imwrite(str(path), img)


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def blank_canvas(width, height, color=(30, 30, 30)):
    return np.full((height, width, 3), color, dtype=np.uint8)
