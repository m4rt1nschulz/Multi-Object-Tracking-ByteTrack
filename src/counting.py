"""Contador de objetos que cruzan una línea virtual (Parte 3.3 de la ficha, propio).

Para cada track se guarda el lado de la línea en que estaba su punto de referencia en el frame
anterior. Si en el frame actual está del otro lado (y el cruce ocurre dentro del segmento), se
cuenta un cruce en la dirección correspondiente. Cada id se cuenta como máximo una vez.

Lado de un punto P respecto de la línea A->B: signo del producto cruz (B - A) x (P - A).
    > 0 y < 0 indican lados opuestos; = 0: sobre la línea. (En ejes matemáticos, con y hacia
    arriba, > 0 es "a la izquierda"; en la imagen la y crece hacia abajo, así que visualmente es al
    revés. Para no depender de eso, in_direction() da la flecha de la dirección "in".)

Dirección: "in" = cruce desde el lado > 0 hacia el lado < 0. Ejemplo: línea horizontal dibujada
de izquierda a derecha -> "in" = hacia arriba en la imagen; línea vertical dibujada de arriba hacia
abajo -> "in" = hacia la derecha.

Punto de referencia: el centro inferior de la caja (los pies de la persona / las ruedas del auto),
que es el que realmente "pisa" la línea dibujada en el suelo.
"""

import numpy as np


def side_of_line(a, b, p):
    """Signo del producto cruz (B - A) x (P - A): +1 o -1 según el lado (lados opuestos dan signos
    opuestos), 0 sobre la línea. Ver la nota del módulo sobre "izquierda" en la imagen."""
    return int(np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))


def segments_intersect(p1, p2, a, b):
    """¿El desplazamiento p1->p2 corta el segmento a-b? (y no solo su prolongación infinita)."""
    d1, d2 = side_of_line(a, b, p1), side_of_line(a, b, p2)
    d3, d4 = side_of_line(p1, p2, a), side_of_line(p1, p2, b)
    return d1 != d2 and d3 != d4


def in_direction(a, b):
    """Vector unitario perpendicular a la línea A->B que apunta hacia donde va un cruce "in"
    (del lado > 0 al lado < 0). Es (B - A) rotado 90°: (dy, -dx) / |B - A|."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = np.hypot(dx, dy)
    return np.array([dy, -dx]) / norm


def anchor_point(box_xyxy):
    """Centro inferior de la caja."""
    x1, _, x2, y2 = box_xyxy[:4]
    return (x1 + x2) / 2.0, y2


class LineCounter:
    def __init__(self, point_a, point_b):
        self.a = tuple(map(float, point_a))
        self.b = tuple(map(float, point_b))
        self.count_in = 0     # cruces del lado > 0 al lado < 0 (dirección de in_direction)
        self.count_out = 0    # cruces en la dirección contraria
        self._last_point = {}   # id -> último punto de referencia visto
        self._counted = set()   # ids ya contados
        self.events = []        # historial de cruces: (id, "in" | "out")

    @property
    def total(self):
        return self.count_in + self.count_out

    def update(self, tracks):
        """tracks: (K, 6) [x1, y1, x2, y2, id, score]. Devuelve los ids que cruzaron en este frame."""
        crossed = []
        for row in np.asarray(tracks).reshape(-1, 6):
            track_id = int(row[4])
            p = anchor_point(row)
            prev = self._last_point.get(track_id)
            self._last_point[track_id] = p
            if prev is None or track_id in self._counted:
                continue
            if segments_intersect(prev, p, self.a, self.b):
                if side_of_line(self.a, self.b, prev) > 0:
                    self.count_in += 1
                    self.events.append((track_id, "in"))
                else:
                    self.count_out += 1
                    self.events.append((track_id, "out"))
                self._counted.add(track_id)
                crossed.append(track_id)
        return crossed
