import numpy as np

from src.tracker.matching import HungarianMatcher, iou_matrix


def cajas_separadas(n, ancho=40, alto=100, separacion=100):
    """n cajas xyxy en fila, sin superposición entre ellas."""
    return np.array([[i * separacion, 50, i * separacion + ancho, 50 + alto] for i in range(n)], float)


def pares_como_set(matches):
    return {(int(i), int(j)) for i, j in matches}


# ------------------------------------------------------------------- IoU
def test_iou_cajas_identicas_es_1():
    a = np.array([[0, 0, 10, 10]])
    np.testing.assert_allclose(iou_matrix(a, a), [[1.0]])


def test_iou_cajas_disjuntas_es_0():
    np.testing.assert_allclose(iou_matrix([[0, 0, 10, 10]], [[20, 20, 30, 30]]), [[0.0]])


def test_iou_valor_calculado_a_mano():
    # A = [0,0,10,10] (área 100), B = [5,0,15,10] (área 100)
    # intersección = 5 x 10 = 50 ; unión = 100 + 100 - 50 = 150 ; IoU = 1/3
    np.testing.assert_allclose(iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]]), [[1 / 3]])


def test_iou_es_simetrica_y_entre_0_y_1():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (20, 2))
    a = np.column_stack([xy, xy + rng.uniform(5, 50, (20, 2))])
    xy = rng.uniform(0, 100, (15, 2))
    b = np.column_stack([xy, xy + rng.uniform(5, 50, (15, 2))])
    m = iou_matrix(a, b)
    assert m.shape == (20, 15)
    assert np.all((m >= 0) & (m <= 1))
    np.testing.assert_allclose(m, iou_matrix(b, a).T)


def test_iou_con_conjunto_vacio():
    assert iou_matrix(np.empty((0, 4)), [[0, 0, 10, 10]]).shape == (0, 1)
    assert iou_matrix([[0, 0, 10, 10]], np.empty((0, 4))).shape == (1, 0)


# ------------------------------------------------------- casos de referencia
def test_caso1_cinco_tracks_con_cinco_detecciones_desordenadas():
    tracks = cajas_separadas(5)
    orden = np.array([3, 0, 4, 1, 2])
    detecciones = tracks[orden] + 3.0  # desplazadas 3 px y en otro orden
    matches, sin_track, sin_det = HungarianMatcher().match(tracks, detecciones)
    # la detección j corresponde al track orden[j]
    assert pares_como_set(matches) == {(int(orden[j]), j) for j in range(5)}
    assert sin_track == [] and sin_det == []


def test_caso2_una_deteccion_desaparece():
    tracks = cajas_separadas(5)
    detecciones = np.delete(tracks, 2, axis=0) + 2.0  # desaparece la del track 2
    matches, sin_track, sin_det = HungarianMatcher().match(tracks, detecciones)
    assert pares_como_set(matches) == {(0, 0), (1, 1), (3, 2), (4, 3)}
    assert sin_track == [2]
    assert sin_det == []


def test_caso3_detecciones_que_no_calzan_con_ningun_track():
    tracks = cajas_separadas(3)
    detecciones = cajas_separadas(3) + [2000, 0, 2000, 0]  # muy lejos de todos
    matches, sin_track, sin_det = HungarianMatcher().match(tracks, detecciones)
    assert len(matches) == 0
    assert sin_track == [0, 1, 2]
    assert sin_det == [0, 1, 2]


# ------------------------------------------------------------ casos extra
def test_aparecen_detecciones_nuevas():
    tracks = cajas_separadas(3)
    nuevas = cajas_separadas(2) + [0, 500, 0, 500]  # lejos, abajo
    detecciones = np.vstack([tracks + 1.0, nuevas])
    matches, sin_track, sin_det = HungarianMatcher().match(tracks, detecciones)
    assert pares_como_set(matches) == {(0, 0), (1, 1), (2, 2)}
    assert sin_track == []
    assert sin_det == [3, 4]


def test_umbral_rechaza_pares_con_iou_bajo():
    tracks = np.array([[0, 0, 10, 10]], float)
    detecciones = np.array([[8, 0, 18, 10]], float)  # IoU = 20 / 180 = 0.11
    matches, sin_track, sin_det = HungarianMatcher(iou_threshold=0.2).match(tracks, detecciones)
    assert len(matches) == 0 and sin_track == [0] and sin_det == [0]
    matches, _, _ = HungarianMatcher(iou_threshold=0.1).match(tracks, detecciones)
    assert pares_como_set(matches) == {(0, 0)}


def test_hungaro_encuentra_el_optimo_donde_greedy_falla():
    """Por qué se usa el algoritmo húngaro y no una asignación greedy.

    IoU:        d0    d1
        A      0.9   0.8
        B      0.7   0.0
    Greedy toma primero el mayor IoU (A-d0 = 0.9) y deja a B sin pareja válida.
    El húngaro minimiza el costo total (1 - IoU): A-d1 + B-d0 = 0.2 + 0.3 = 0.5,
    mejor que A-d0 + B-d1 = 0.1 + 1.0 = 1.1, y asocia a ambos.
    """
    iou = np.array([[0.9, 0.8], [0.7, 0.0]])
    matches, sin_track, sin_det = HungarianMatcher().match_from_iou(iou)
    assert pares_como_set(matches) == {(0, 1), (1, 0)}
    assert sin_track == [] and sin_det == []


def test_sin_tracks_o_sin_detecciones():
    m = HungarianMatcher()
    matches, sin_track, sin_det = m.match(np.empty((0, 4)), cajas_separadas(2))
    assert len(matches) == 0 and sin_track == [] and sin_det == [0, 1]
    matches, sin_track, sin_det = m.match(cajas_separadas(2), np.empty((0, 4)))
    assert len(matches) == 0 and sin_track == [0, 1] and sin_det == []


def test_cada_deteccion_se_asigna_a_lo_mas_una_vez():
    rng = np.random.default_rng(1)
    base = cajas_separadas(6, separacion=30)  # cajas que se superponen entre sí
    tracks = base + rng.normal(0, 3, base.shape)
    detecciones = base + rng.normal(0, 3, base.shape)
    matches, _, _ = HungarianMatcher().match(tracks, detecciones)
    assert len(set(matches[:, 0])) == len(matches)
    assert len(set(matches[:, 1])) == len(matches)
