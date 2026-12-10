"""Menú de demos para la evaluación: lanza cada demo con los argumentos correctos.

Evita escribir comandos largos en vivo. Cada opción ejecuta uno de los scripts del repo (los mismos
del README) con subprocess; al cerrar la ventana de la demo se vuelve al menú.

Uso (desde la raíz del repo):
    uv run python scripts/demo.py            # menú
    uv run python scripts/demo.py 5          # lanza directo la opción 5
    uv run python scripts/demo.py --list     # solo muestra las opciones y sus comandos
La opción "video nuevo" pregunta la ruta (un video .mp4/.mov o una carpeta de imágenes), qué contar,
la línea (2 clics o coordenadas) y el modo (en vivo o revisión); si el video es de ~60 FPS usa
--stride 2 automáticamente. La opción "convertir" pasa un video a carpeta de imágenes (plan B).
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.mot_io import read_seqinfo  # noqa: E402
from src.utils.video_io import auto_stride, video_info  # noqa: E402

# (título, argumentos del script); "nuevo" y "convertir" = opciones que preguntan la ruta
DEMOS = [
    ("Kalman: caja sintética con oclusión simulada",
     ["scripts/plot_kalman_example.py"]),
    ("Kalman: peatón real de MOT17-09 (id 12), oclusión simulada",
     ["scripts/plot_kalman_example.py", "--mode", "mot17"]),
    ("Húngaro: 4 casos (incluye greedy vs húngaro)",
     ["scripts/plot_matching_example.py"]),
    ("Húngaro dentro de BYTE, frame a frame (MOT17-09)",
     ["scripts/plot_matching_example.py", "--mode", "tracker"]),
    ("SORT vs BYTE lado a lado (MOT17-02 desde el frame 300; pausar en el 315)",
     ["scripts/run_tracker.py", "--seqs", "MOT17-02", "--tracker", "both", "--show", "--show-low",
      "--start", "300"]),
    ("CMC: puntos RANSAC, predicción con/sin CMC y alineación (MOT17-10)",
     ["scripts/plot_cmc_example.py"]),
    ("Tracking BYTE + CMC con cámara en movimiento (MOT17-10)",
     ["scripts/run_tracker.py", "--seqs", "MOT17-10", "--tracker", "byte", "--split", "val_half", "--cmc",
      "--show"]),
    ("Apariencia: similitud coseno entre recortes (MOT17-09)",
     ["scripts/plot_appearance_example.py"]),
    ("Tabla de resultados con TrackEval (SORT vs BYTE, MOT17 half-val)",
     ["scripts/evaluate.py", "--results", "results", "--trackers", "sort", "byte"]),
    ("Video propio: entrada del DIE, conteo SORT vs BYTE",
     ["scripts/track_video.py", "--video", "data/videos/entrada_die_01.mov", "--classes", "person",
      "--stride", "2", "--line", "620", "620", "980", "980"]),
    ("VIDEO NUEVO: tracking + conteo SORT vs BYTE", "nuevo"),
    ("Convertir un video a carpeta de imágenes (plan B; luego usar la opción anterior)", "convertir"),
]

VEHICLES = ["car", "motorcycle", "bus", "truck"]


def clean_path(text):
    """Ruta escrita o arrastrada a la terminal: PowerShell/VSCode pueden agregar "& " y comillas."""
    return text.strip().removeprefix("&").strip().strip('"').strip("'")


def resolve_input(path):
    """Ruta absoluta de la entrada; una carpeta convertida (que contiene img1/) se cambia por su img1."""
    p = Path(path)
    if p.is_dir() and (p / "img1").is_dir():
        p = p / "img1"
    return p.resolve()


def input_fps(path):
    """FPS de la entrada: el del video, o el de seqinfo.ini junto a la carpeta de imágenes (30 si no hay).

    Lanza ValueError si OpenCV no puede abrir el video.
    """
    if path.is_dir():
        if (path.parent / "seqinfo.ini").exists():
            return float(read_seqinfo(path.parent)["frame_rate"])
        return 30.0
    return video_info(path)["fps"]


def parse_line(text):
    """'x1 y1 x2 y2' -> lista de 4 strings; vacío -> None (la línea se elige con 2 clics)."""
    values = text.replace(",", " ").split()
    if not values:
        return None
    if len(values) != 4:
        raise ValueError("la línea necesita 4 números: x1 y1 x2 y2")
    return [str(float(v)) for v in values]


def new_video_args(path, fps, what="", mode="", line=None):
    """Argumentos de track_video.py para una entrada ya validada (path absoluto, fps conocidos)."""
    classes = {"v": VEHICLES, "t": ["person", "bicycle", *VEHICLES]}.get(what, ["person"])
    args = ["scripts/track_video.py", "--video", str(path), "--classes", *classes,
            "--stride", str(auto_stride(fps))]                      # 60 FPS -> se procesa como 30
    if line:
        args += ["--line", *line]
    if mode == "r":
        args.append("--review")
    return args


def ask_new_video():
    """Pregunta lo necesario para el video nuevo y arma los argumentos de track_video.py."""
    path = clean_path(input("Ruta del video o de la carpeta de imágenes (arrastra aquí o escríbela): "))
    if not path or not Path(path).exists():
        print(f"No existe: {path}")
        return None
    path = resolve_input(path)
    try:
        fps = input_fps(path)
    except ValueError as e:
        print(f"{e}\nPlan C: exporta el video a MP4 (H.264) con otro programa y vuelve a intentarlo.")
        return None
    what = input("¿Qué contar? [p] personas (Enter) / [v] vehículos / [t] todo: ").strip().lower()
    try:
        line = parse_line(input("Línea: [Enter] 2 clics sobre el video / o escribe x1 y1 x2 y2: "))
    except ValueError as e:
        print(e)
        return None
    mode = input("¿Modo? [Enter] en vivo / [r] revisión con flechas (procesa primero): ").strip().lower()
    args = new_video_args(path, fps, what, mode, line)
    print(f"Entrada a {fps:.0f} FPS -> --stride {auto_stride(fps)}."
          + ("" if line else " Al abrirse, haz 2 clics para la línea de conteo y presiona una tecla."))
    return args


def ask_convert():
    """Pregunta el video a convertir y arma los argumentos de video_to_frames.py."""
    path = clean_path(input("Video a convertir (arrastra aquí o escríbelo): "))
    if not path or not Path(path).is_file():
        print(f"No existe el archivo: {path}")
        return None
    print("Al terminar, elige la opción VIDEO NUEVO y arrastra la carpeta <video>_frames.")
    return ["scripts/video_to_frames.py", "--video", str(Path(path).resolve())]


def demo_args(spec):
    """Lista de argumentos de una opción del menú (pregunta lo necesario en las interactivas)."""
    if spec == "nuevo":
        return ask_new_video()
    if spec == "convertir":
        return ask_convert()
    return spec


def run(args):
    cmd = [sys.executable, *args]
    print("\n> uv run python " + " ".join(args) + "\n")
    subprocess.run(cmd, cwd=REPO_ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("option", nargs="?", type=int, help="número de la demo a lanzar directo")
    parser.add_argument("--list", action="store_true", help="mostrar opciones y comandos sin ejecutar")
    args = parser.parse_args()

    if args.list:
        for i, (title, spec) in enumerate(DEMOS, 1):
            cmd = "uv run python " + " ".join(spec) if isinstance(spec, list) else "(pregunta la ruta)"
            print(f"{i:2d}. {title}\n      {cmd}")
        return
    if args.option:
        chosen = demo_args(DEMOS[args.option - 1][1])
        if chosen:                       # None = se canceló (ruta inexistente, video ilegible, ...)
            run(chosen)
        return
    while True:
        print("\n=== Demos: Multi-Object Tracking con ByteTrack ===")
        for i, (title, _) in enumerate(DEMOS, 1):
            print(f"{i:2d}. {title}")
        choice = input("Número de la demo (q para salir): ").strip().lower()
        if choice in ("q", "salir", ""):
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(DEMOS):
            print("Opción no válida")
            continue
        chosen = demo_args(DEMOS[int(choice) - 1][1])
        if chosen:
            run(chosen)


if __name__ == "__main__":
    main()
