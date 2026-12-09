import cv2
import numpy as np
import pytest

from src.utils.sequence import MOTSequence


@pytest.fixture
def secuencia_falsa(tmp_path):
    """Secuencia de 3 frames con la estructura de data/MOT17/secuencias/<SEQ>/."""
    seq = tmp_path / "MOT17-99"
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    (seq / "det").mkdir()
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=MOT17-99\nimDir=img1\nframeRate=30\nseqLength=3\n"
        "imWidth=64\nimHeight=48\nimExt=.jpg\n")
    for f in range(1, 4):
        cv2.imwrite(str(seq / "img1" / f"{f:06d}.jpg"), np.zeros((48, 64, 3), np.uint8))
    (seq / "gt" / "gt.txt").write_text("1,1,10,10,10,20,1,1,1.0\n2,1,11,10,10,20,1,1,1.0\n")
    (seq / "det" / "yolox_ablation.txt").write_text(
        "1,-1,10,10,10,20,0.9,1,-1,-1\n1,-1,40,10,10,20,0.2,1,-1,-1\n3,-1,12,10,10,20,0.8,1,-1,-1\n")
    (seq / "det" / "frcnn.txt").write_text("1,-1,10,10,10,20,1\n")
    return seq


def test_info_y_frames(secuencia_falsa):
    s = MOTSequence(secuencia_falsa)
    assert s.name == "MOT17-99"
    assert s.num_frames == 3
    assert list(s.frames) == [1, 2, 3]
    assert s.detection_sources() == ["frcnn", "yolox_ablation"]


def test_imagen(secuencia_falsa):
    assert MOTSequence(secuencia_falsa).image(2).shape == (48, 64, 3)


def test_detecciones_por_frame_y_por_fuente(secuencia_falsa):
    s = MOTSequence(secuencia_falsa)
    np.testing.assert_allclose(s.detections(1), [[10, 10, 20, 30, 0.9], [40, 10, 50, 30, 0.2]])
    assert s.detections(2).shape == (0, 5)            # frame sin detecciones
    assert s.detections(1, min_score=0.5).shape == (1, 5)
    assert s.detections(1, source="frcnn").shape == (1, 5)


def test_fuente_inexistente_da_error_claro(secuencia_falsa):
    with pytest.raises(FileNotFoundError):
        MOTSequence(secuencia_falsa).detections(1, source="sdp")


def test_gt_por_frame(secuencia_falsa):
    s = MOTSequence(secuencia_falsa)
    np.testing.assert_allclose(s.gt(2), [[11, 10, 21, 30, 1, 1.0]])
    assert s.gt(3).shape == (0, 6)
