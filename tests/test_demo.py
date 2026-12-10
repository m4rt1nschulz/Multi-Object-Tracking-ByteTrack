"""Tests del menú de demos (scripts/demo.py): rutas arrastradas, carpetas convertidas, FPS,
línea de conteo y argumentos que se pasan a track_video.py, sin abrir ventanas ni correr YOLO."""

from pathlib import Path

import cv2
import numpy as np
import pytest

import scripts.demo as demo
from src.detection.yolo_detector import COCO_CLASSES
from src.utils.video_io import video_to_frames

REPO = Path(__file__).resolve().parents[1]


def make_video(path, n=4, fps=60.0):
    """Video sintético de n frames negros (basta para leer FPS y convertir)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(n):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    return path


def feed(monkeypatch, *answers):
    """Simula lo que el usuario escribe en cada input() del menú, en orden."""
    answers = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))


@pytest.mark.parametrize("typed, expected", [
    (r"& 'E:\videos\nuevo.MOV'", r"E:\videos\nuevo.MOV"),        # arrastrado en PowerShell
    (r'"C:\mis videos\nuevo.mp4"', r"C:\mis videos\nuevo.mp4"),   # arrastrado con espacios
    ("  data/videos/nuevo.mp4  ", "data/videos/nuevo.mp4"),       # escrito a mano
])
def test_clean_path(typed, expected):
    assert demo.clean_path(typed) == expected


def test_resolve_input(tmp_path):
    (tmp_path / "conv" / "img1").mkdir(parents=True)
    assert demo.resolve_input(tmp_path / "conv") == (tmp_path / "conv" / "img1").resolve()
    assert demo.resolve_input(tmp_path / "conv" / "img1") == (tmp_path / "conv" / "img1").resolve()
    video = make_video(tmp_path / "v.mp4")
    assert demo.resolve_input(video) == video.resolve()


def test_input_fps(tmp_path):
    video = make_video(tmp_path / "v.mp4", fps=60)
    assert demo.input_fps(video) == pytest.approx(60)
    video_to_frames(video, tmp_path / "conv")                    # 60 FPS -> carpeta a 30
    assert demo.input_fps(tmp_path / "conv" / "img1") == 30
    (tmp_path / "solo_imagenes").mkdir()
    assert demo.input_fps(tmp_path / "solo_imagenes") == 30      # sin seqinfo.ini
    broken = tmp_path / "roto.mov"
    broken.write_text("no es video")
    with pytest.raises(ValueError):
        demo.input_fps(broken)


def test_parse_line():
    assert demo.parse_line("") is None
    assert demo.parse_line("620 620 980 980") == ["620.0", "620.0", "980.0", "980.0"]
    assert demo.parse_line("1,2, 3,4") == ["1.0", "2.0", "3.0", "4.0"]
    with pytest.raises(ValueError):
        demo.parse_line("1 2 3")


def test_new_video_args():
    args = demo.new_video_args("/v.mp4", 59.94, what="v", mode="r", line=["1.0", "2.0", "3.0", "4.0"])
    assert args == ["scripts/track_video.py", "--video", "/v.mp4", "--classes", "car", "motorcycle",
                    "bus", "truck", "--stride", "2", "--line", "1.0", "2.0", "3.0", "4.0", "--review"]
    args = demo.new_video_args("/v.mp4", 30)                      # Enter en todo: personas, en vivo
    assert args == ["scripts/track_video.py", "--video", "/v.mp4", "--classes", "person", "--stride", "1"]
    for what in ("p", "v", "t"):                                  # clases válidas para el detector
        classes = demo.new_video_args("/v.mp4", 30, what=what)[4:-2]
        assert set(classes) <= set(COCO_CLASSES)


def test_ask_new_video_full_flow(tmp_path, monkeypatch):
    """Lo que pasa al elegir VIDEO NUEVO y arrastrar un .MOV de 60 FPS."""
    video = make_video(tmp_path / "NUEVO.MOV", fps=60)
    feed(monkeypatch, f"& '{video}'", "", "", "")                 # ruta, personas, 2 clics, en vivo
    args = demo.ask_new_video()
    assert args == ["scripts/track_video.py", "--video", str(video.resolve()), "--classes", "person",
                    "--stride", "2"]


def test_ask_new_video_with_converted_folder(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.mp4", fps=60)
    video_to_frames(video, tmp_path / "v_frames")
    feed(monkeypatch, str(tmp_path / "v_frames"), "t", "0 240 1920 240", "r")
    args = demo.ask_new_video()
    assert args[2] == str((tmp_path / "v_frames" / "img1").resolve())   # se usa su img1
    assert args[args.index("--stride") + 1] == "1"                       # ya está a 30 FPS
    assert args[-6:] == ["--line", "0.0", "240.0", "1920.0", "240.0", "--review"]


def test_ask_new_video_cancels(tmp_path, monkeypatch, capsys):
    feed(monkeypatch, str(tmp_path / "no_existe.mp4"))
    assert demo.ask_new_video() is None
    broken = tmp_path / "roto.MOV"
    broken.write_text("no es video")
    feed(monkeypatch, str(broken))
    assert demo.ask_new_video() is None
    assert "Plan C" in capsys.readouterr().out
    video = make_video(tmp_path / "v.mp4")
    feed(monkeypatch, str(video), "", "1 2 3")                    # línea con 3 números
    assert demo.ask_new_video() is None


def test_ask_convert(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.MP4")
    feed(monkeypatch, f'"{video}"')
    assert demo.ask_convert() == ["scripts/video_to_frames.py", "--video", str(video.resolve())]
    feed(monkeypatch, str(tmp_path))                              # una carpeta no es un video
    assert demo.ask_convert() is None


def test_cancelled_option_does_not_run_anything(tmp_path, monkeypatch):
    """Regresión: antes, una ruta inexistente en la opción directa ejecutaba `python` sin argumentos."""
    calls = []
    monkeypatch.setattr(demo, "run", calls.append)
    monkeypatch.setattr("sys.argv", ["demo.py", str(len(demo.DEMOS) - 1)])   # VIDEO NUEVO
    feed(monkeypatch, str(tmp_path / "no_existe.mp4"))
    demo.main()
    assert calls == []


def test_menu_scripts_exist():
    """Cada opción fija del menú apunta a un script que existe en el repo."""
    for _title, spec in demo.DEMOS:
        if isinstance(spec, list):
            assert (REPO / spec[0]).is_file(), spec[0]
        else:
            assert spec in ("nuevo", "convertir")
