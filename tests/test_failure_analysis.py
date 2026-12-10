import numpy as np

from src.failure_analysis import find_id_switches, results_to_frame_dict


def fila(x, ident):
    return [x, 100, x + 40, 200, ident, 1.0]


def test_sin_cambios_de_identidad():
    gt = {f: np.array([fila(100 + f, 1)]) for f in range(1, 11)}
    tr = {f: np.array([fila(101 + f, 7)]) for f in range(1, 11)}
    assert find_id_switches(gt, tr) == []


def test_detecta_un_cambio_directo():
    gt = {f: np.array([fila(100, 1)]) for f in range(1, 11)}
    tr = {f: np.array([fila(100, 7 if f <= 5 else 9)]) for f in range(1, 11)}
    (sw,) = find_id_switches(gt, tr)
    assert (sw.frame, sw.gt_id, sw.old_track_id, sw.new_track_id, sw.gap) == (6, 1, 7, 9, 0)


def test_detecta_cambio_tras_un_hueco():
    gt = {f: np.array([fila(100, 1)]) for f in range(1, 11)}
    tr = {f: np.array([fila(100, 7)]) for f in range(1, 4)}          # frames 1-3 con id 7
    tr.update({f: np.array([fila(100, 9)]) for f in range(8, 11)})   # 4-7 perdido, luego id 9
    (sw,) = find_id_switches(gt, tr)
    assert (sw.frame, sw.last_frame_old, sw.gap) == (8, 3, 4)


def test_intercambio_entre_dos_personas_son_dos_cambios():
    gt = {f: np.array([fila(100, 1), fila(300, 2)]) for f in range(1, 7)}
    tr = {f: np.array([fila(100, 7), fila(300, 8)]) for f in range(1, 4)}
    tr.update({f: np.array([fila(100, 8), fila(300, 7)]) for f in range(4, 7)})
    assert len(find_id_switches(gt, tr)) == 2


def test_continuidad_no_cuenta_cambio_si_otro_track_se_superpone_un_poco_mas():
    """La persona sigue emparejada con el id 7 (IoU alto) aunque el id 9 aparezca con IoU mayor."""
    gt = {f: np.array([fila(100, 1)]) for f in range(1, 6)}
    tr = {1: np.array([fila(100, 7)]), 2: np.array([fila(100, 7)])}
    for f in (3, 4, 5):
        tr[f] = np.array([fila(108, 7), fila(101, 9)])  # id 7: IoU ~0.67 ; id 9: IoU ~0.95
    assert find_id_switches(gt, tr) == []


def test_results_to_frame_dict():
    rows = [[1, 5, 10, 20, 30, 60, 0.9], [2, 5, 12, 20, 30, 60, 0.8]]
    d = results_to_frame_dict(rows)
    np.testing.assert_allclose(d[1], [[10, 20, 40, 80, 5, 0.9]])
    assert sorted(d) == [1, 2]
