import numpy as np

from src.utils.detection_check import classify_detections


def gt_row(x1, y1, x2, y2, cls):
    """Fila con el formato que usa classify_detections: [frame, id, x1, y1, x2, y2, conf, class]."""
    return [1, 1, x1, y1, x2, y2, 1, cls]


def test_asigna_la_clase_del_gt_con_mayor_iou():
    gt = np.array([gt_row(0, 0, 40, 100, 1), gt_row(200, 50, 400, 150, 3)])  # peatón y auto
    dets = np.array([[2, 2, 40, 100], [205, 50, 400, 150], [600, 600, 650, 700]])
    classes, ious = classify_detections(dets, gt)
    assert classes.tolist() == [1, 3, 0]   # el tercero no calza con nada
    assert ious[0] > 0.9 and ious[2] == 0


def test_iou_bajo_cuenta_como_sin_gt():
    gt = np.array([gt_row(0, 0, 40, 100, 1)])
    classes, _ = classify_detections(np.array([[30, 0, 70, 100]]), gt)  # IoU = 10/70
    assert classes.tolist() == [0]


def test_sin_detecciones_o_sin_gt():
    assert classify_detections(np.empty((0, 4)), np.array([gt_row(0, 0, 1, 1, 1)]))[0].size == 0
    assert classify_detections(np.array([[0, 0, 1, 1]]), np.empty((0, 8)))[0].tolist() == [0]
