import numpy as np
import pytest

from src.utils.mot_io import load_detections, load_gt, read_seqinfo


def escribir(tmp_path, nombre, contenido):
    ruta = tmp_path / nombre
    ruta.write_text(contenido)
    return ruta


def test_load_detections_formato_yolox_10_columnas(tmp_path):
    ruta = escribir(tmp_path, "dets.txt",
                    "1,-1,10,20,30,60,0.95,1,-1,-1\n"
                    "1,-1,100,100,20,40,0.30,1,-1,-1\n"
                    "3,-1,5,5,10,10,0.05,1,-1,-1\n")
    dets = load_detections(ruta)
    assert sorted(dets) == [1, 3]               # el frame 2 no tiene detecciones
    assert dets[1].shape == (2, 5)
    np.testing.assert_allclose(dets[1][0], [10, 20, 40, 80, 0.95])  # xywh -> xyxy


def test_load_detections_formato_det_7_columnas(tmp_path):
    ruta = escribir(tmp_path, "det.txt", "2,-1,10,20,30,60,1\n")
    dets = load_detections(ruta)
    np.testing.assert_allclose(dets[2], [[10, 20, 40, 80, 1.0]])


def test_load_detections_min_score(tmp_path):
    ruta = escribir(tmp_path, "dets.txt",
                    "1,-1,10,20,30,60,0.95,1,-1,-1\n"
                    "1,-1,100,100,20,40,0.30,1,-1,-1\n"
                    "3,-1,5,5,10,10,0.05,1,-1,-1\n")
    dets = load_detections(ruta, min_score=0.5)
    assert list(dets) == [1]
    assert dets[1].shape == (1, 5)


def test_load_gt_filtra_peatones_e_ignorados(tmp_path):
    ruta = escribir(tmp_path, "gt.txt",
                    "1,1,10,20,30,60,1,1,0.9\n"    # peatón válido
                    "1,2,50,50,30,60,0,1,0.5\n"    # conf = 0 -> ignorado
                    "1,3,80,80,30,60,1,3,1.0\n"    # class 3 (auto) -> no es peatón
                    "2,1,12,20,30,60,1,1,0.8\n")
    gt = load_gt(ruta)
    assert sorted(gt) == [1, 2]
    np.testing.assert_allclose(gt[1], [[10, 20, 40, 80, 1, 0.9]])

    todo = load_gt(ruta, pedestrians_only=False)
    assert todo[1].shape == (3, 6)


def test_read_seqinfo(tmp_path):
    escribir(tmp_path, "seqinfo.ini",
             "[Sequence]\nname=MOT17-04-FRCNN\nimDir=img1\nframeRate=30\n"
             "seqLength=1050\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n")
    info = read_seqinfo(tmp_path)
    assert info["seq_length"] == 1050
    assert info["width"] == 1920
    assert info["img_dir"] == tmp_path / "img1"


def test_read_seqinfo_sin_archivo_da_error_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        read_seqinfo(tmp_path / "MOT17-99")
