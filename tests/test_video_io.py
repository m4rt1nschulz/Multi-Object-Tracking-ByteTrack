"""Tests de src/utils/video_io.py (video -> carpeta de imágenes con formato MOT17) y de la lectura
de videos en track_video.py.

Los videos de prueba son sintéticos: el frame k es gris uniforme de nivel 20*k, así se puede
comprobar qué frames se guardaron y en qué orden aunque la compresión cambie un poco los valores.
"""

import cv2
import numpy as np
import pytest

from scripts.track_video import FrameSource
from src.utils.mot_io import read_seqinfo
from src.utils.sequence import MOTSequence
from src.utils.video_io import auto_stride, video_info, video_to_frames

W, H = 64, 48


def make_video(path, n=10, fps=30.0):
    """Escribe un video de n frames (frame k = gris 20*k) y devuelve su ruta.

    Se escribe como .mp4 y después se renombra: así se prueban nombres como NUEVO.MOV o VIDEO.MP4
    (OpenCV reconoce el contenido, no la extensión).
    """
    tmp = path.with_name("tmp_escritura.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k in range(n):
        writer.write(np.full((H, W, 3), 20 * k, np.uint8))
    writer.release()
    tmp.rename(path)
    return path


def gray_level(img):
    """Nivel de gris medio de un frame (para saber qué frame es: k ≈ nivel / 20)."""
    return float(img.mean())


@pytest.mark.parametrize("name", ["video.mp4", "NUEVO.MP4", "nuevo.MOV", "clip.mov"])
def test_video_info_reads_fps_frames_and_size(tmp_path, name):
    video = make_video(tmp_path / name, n=10, fps=30)
    info = video_info(video)
    assert info["fps"] == pytest.approx(30.0)
    assert info["frames"] == 10
    assert (info["width"], info["height"]) == (W, H)


def test_video_info_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_info(tmp_path / "no_existe.mp4")
    broken = tmp_path / "roto.mp4"
    broken.write_text("esto no es un video")
    with pytest.raises(ValueError, match="no puede abrir"):
        video_info(broken)


@pytest.mark.parametrize("fps, expected", [(25, 1), (30, 1), (29.97, 1), (50, 2), (59.94, 2), (60, 2)])
def test_auto_stride(fps, expected):
    assert auto_stride(fps) == expected


def test_video_to_frames_writes_mot17_structure(tmp_path):
    video = make_video(tmp_path / "NUEVO.MOV", n=10, fps=30)
    out = tmp_path / "nuevo_frames"
    seq = video_to_frames(video, out)

    names = sorted(p.name for p in (out / "img1").iterdir())
    assert names == [f"{i:06d}.jpg" for i in range(1, 11)]      # 1-indexados, como MOT17
    assert seq["stride"] == 1 and seq["seqLength"] == 10
    info = read_seqinfo(out)                                     # el lector de MOT17 lo entiende
    assert info["frame_rate"] == 30 and info["seq_length"] == 10
    assert (info["width"], info["height"]) == (W, H)
    for i in range(1, 11):                                       # orden correcto: frame i = nivel 20*(i-1)
        assert gray_level(cv2.imread(str(out / "img1" / f"{i:06d}.jpg"))) == pytest.approx(20 * (i - 1), abs=4)


def test_video_to_frames_60fps_keeps_one_of_two(tmp_path):
    video = make_video(tmp_path / "v60.mp4", n=10, fps=60)
    out = tmp_path / "v60_frames"
    seq = video_to_frames(video, out)                            # stride automático = 2
    assert seq["stride"] == 2 and seq["seqLength"] == 5 and seq["frameRate"] == 30
    levels = [gray_level(cv2.imread(str(p))) for p in sorted((out / "img1").iterdir())]
    assert levels == pytest.approx([0, 40, 80, 120, 160], abs=4)  # frames 0, 2, 4, 6, 8


def test_video_to_frames_max_frames_and_explicit_stride(tmp_path):
    video = make_video(tmp_path / "v.mp4", n=10, fps=30)
    seq = video_to_frames(video, tmp_path / "out", stride=2, max_frames=5)   # lee 0..4, guarda 0, 2, 4
    assert seq["seqLength"] == 3 and seq["frameRate"] == 15


def test_video_to_frames_does_not_overwrite(tmp_path):
    video = make_video(tmp_path / "v.mp4", n=3)
    video_to_frames(video, tmp_path / "out")
    with pytest.raises(FileExistsError):
        video_to_frames(video, tmp_path / "out")


def test_converted_folder_is_read_like_mot17(tmp_path):
    """MOTSequence (la misma clase que lee MOT17) abre la carpeta convertida."""
    video = make_video(tmp_path / "v.mp4", n=4)
    video_to_frames(video, tmp_path / "seq")
    seq = MOTSequence(tmp_path / "seq")
    assert seq.num_frames == 4
    assert seq.image(4).shape == (H, W, 3)


def test_frame_source_video_and_converted_folder_give_same_frames(tmp_path):
    """track_video.py ve los mismos frames (y los FPS reales) leyendo el video o la carpeta."""
    video = make_video(tmp_path / "NUEVO.MP4", n=8, fps=25)
    video_to_frames(video, tmp_path / "seq")
    from_video = FrameSource(str(video))
    from_folder = FrameSource(str(tmp_path / "seq" / "img1"))
    assert from_video.fps == pytest.approx(25) and from_folder.fps == 25    # FPS desde seqinfo.ini
    levels_video = [gray_level(f) for f in from_video]
    levels_folder = [gray_level(f) for f in from_folder]
    assert len(levels_video) == len(levels_folder) == 8
    assert levels_folder == pytest.approx(levels_video, abs=4)


@pytest.mark.parametrize("k", [0, 3, 7])
def test_frame_source_read_k_matches_iteration(tmp_path, k):
    """--review vuelve a leer el frame k con read(k): debe ser el mismo frame que se procesó."""
    video = make_video(tmp_path / "v.mp4", n=8)
    source = FrameSource(str(video))
    iterated = [gray_level(f) for f in source]
    assert gray_level(source.read(k)) == pytest.approx(iterated[k], abs=1)
