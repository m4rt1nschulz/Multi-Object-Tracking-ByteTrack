import numpy as np

from src.counting import LineCounter, in_direction, segments_intersect, side_of_line


def track(track_id, cx, bottom, w=20, h=60):
    """Fila de track con el centro inferior en (cx, bottom)."""
    return [cx - w / 2, bottom - h, cx + w / 2, bottom, track_id, 0.9]


# Línea horizontal y = 100, de x = 0 a x = 200 (dirección A->B hacia la derecha).
# En coordenadas de imagen (y hacia abajo), "izquierda" de A->B es y < 100 (arriba).
A, B = (0, 100), (200, 100)


def test_lado_de_la_linea():
    assert side_of_line(A, B, (50, 50)) != side_of_line(A, B, (50, 150))
    assert side_of_line(A, B, (50, 100)) == 0


def test_interseccion_solo_dentro_del_segmento():
    assert segments_intersect((50, 90), (50, 110), A, B)
    assert not segments_intersect((300, 90), (300, 110), A, B)  # cruza la prolongación, no el segmento


def test_cuenta_un_cruce_hacia_abajo_y_otro_hacia_arriba():
    c = LineCounter(A, B)
    for y in range(60, 140, 10):                    # id 1 baja y cruza
        c.update(np.array([track(1, 50, y)]))
    for y in range(140, 60, -10):                   # id 2 sube y cruza
        c.update(np.array([track(2, 150, y)]))
    assert c.total == 2
    assert {c.count_in, c.count_out} == {1}         # uno en cada dirección
    assert sorted(c.events) == [(1, "out"), (2, "in")]  # y quedan registrados con su dirección


def test_un_id_se_cuenta_una_sola_vez_aunque_vuelva_a_cruzar():
    c = LineCounter(A, B)
    for y in [80, 120, 80, 120]:
        c.update(np.array([track(1, 50, y)]))
    assert c.total == 1


def test_objeto_que_no_cruza_no_se_cuenta():
    c = LineCounter(A, B)
    for y in range(20, 90, 10):
        c.update(np.array([track(1, 50, y)]))
    assert c.total == 0


def test_cruce_fuera_del_segmento_no_se_cuenta():
    c = LineCounter(A, B)
    for y in range(60, 140, 10):
        c.update(np.array([track(1, 350, y)]))
    assert c.total == 0


def test_devuelve_los_ids_que_cruzaron_en_el_frame():
    c = LineCounter(A, B)
    c.update(np.array([track(1, 50, 90), track(2, 150, 90)]))
    assert sorted(c.update(np.array([track(1, 50, 110), track(2, 150, 95)]))) == [1]


def test_flecha_in_apunta_hacia_donde_se_cuenta_in():
    # Línea horizontal A->B hacia la derecha: el id 2 del test anterior sube y se cuenta "in"
    np.testing.assert_allclose(in_direction(A, B), [0, -1])          # hacia arriba en la imagen
    # Línea vertical de arriba hacia abajo: "in" = hacia la derecha
    np.testing.assert_allclose(in_direction((100, 0), (100, 200)), [1, 0])
    # Comprobación con el contador: moverse en la dirección de la flecha cuenta "in"
    a, b = (100, 0), (100, 200)
    c = LineCounter(a, b)
    c.update(np.array([track(1, 80, 100)]))
    c.update(np.array([track(1, 120, 100)]))                       # cruza hacia la derecha
    assert c.events == [(1, "in")]
