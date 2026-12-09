import numpy as np

from src.utils.boxes import xywh_to_xyxy, xyxy_to_xywh, xyxy_to_xyah, xyah_to_xyxy


def test_xywh_to_xyxy_valor_conocido():
    np.testing.assert_allclose(xywh_to_xyxy([10, 20, 30, 60]), [10, 20, 40, 80])


def test_xyxy_to_xyah_valor_conocido():
    # caja de 30 x 60 con esquina en (10, 20): centro (25, 50), a = 0.5, h = 60
    np.testing.assert_allclose(xyxy_to_xyah([10, 20, 40, 80]), [25, 50, 0.5, 60])


def test_ida_y_vuelta_varias_cajas():
    rng = np.random.default_rng(0)
    xywh = np.column_stack([rng.uniform(0, 1000, 50), rng.uniform(0, 1000, 50),
                            rng.uniform(5, 200, 50), rng.uniform(5, 400, 50)])
    xyxy = xywh_to_xyxy(xywh)
    np.testing.assert_allclose(xyxy_to_xywh(xyxy), xywh)
    np.testing.assert_allclose(xyah_to_xyxy(xyxy_to_xyah(xyxy)), xyxy)


def test_no_modifica_la_entrada():
    original = np.array([10.0, 20.0, 30.0, 60.0])
    copia = original.copy()
    xywh_to_xyxy(original)
    np.testing.assert_array_equal(original, copia)
