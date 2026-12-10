import numpy as np

from src.utils.visualization import ROJO, Visualizer, blank_canvas


def test_color_por_id_es_fijo_y_distinto_entre_ids():
    assert Visualizer.color_for_id(7) == Visualizer.color_for_id(7)
    colores = {Visualizer.color_for_id(i) for i in range(1, 30)}
    assert len(colores) == 29


def test_draw_box_pinta_el_borde_con_el_color_pedido():
    img = blank_canvas(100, 100, color=(0, 0, 0))
    Visualizer(thickness=1).draw_box(img, [10, 10, 50, 60], ROJO)
    assert tuple(img[10, 30]) == ROJO     # borde superior
    assert tuple(img[30, 30]) == (0, 0, 0)  # el interior no se pinta


def test_draw_matches_no_falla_con_conjuntos_vacios():
    img = blank_canvas(200, 200)
    vis = Visualizer()
    vis.draw_matches(img, np.empty((0, 4)), np.empty((0, 4)), np.empty((0, 2), int), [], [])
    vis.draw_tracks(img, np.empty((0, 6)))
    vis.draw_detections(img, np.empty((0, 5)))
