"""Demo del filtro de Kalman propio siguiendo UNA caja (sugerencia del tutor).

    Verde : estimación del filtro de Kalman
    Rojo  : detección actual (observación ruidosa)
    Gris  : posición real (ground truth), como referencia

Modos:
    synthetic (por defecto): caja que se mueve a velocidad constante sobre un fondo negro,
                             con observaciones ruidosas.
    mot17                  : un peatón real del GT de MOT17 sobre los frames reales,
                             con ruido artificial agregado a su caja (la caja roja NO es una
                             detección de YOLOX: es el GT + ruido, para poder medir el error).

En ambos modos se SIMULA una oclusión (--occlusion, frames 100-125 de la trayectoria por defecto):
en esos frames no se le entrega detección al filtro, que solo predice; la caja verde sigue avanzando
con la velocidad estimada y se va alejando de la real.

El filtro se corre completo ANTES de mostrar (es secuencial: un paso no se puede "deshacer"); así
se puede retroceder y avanzar frame a frame mirando estados ya calculados.

Uso (desde la raíz del repo):
    python scripts/plot_kalman_example.py
    python scripts/plot_kalman_example.py --mode mot17                     # MOT17-09, peatón 12
    python scripts/plot_kalman_example.py --mode mot17 --seq MOT17-02 --track-id 34
    python scripts/plot_kalman_example.py --save salida.mp4 --no-window

Teclas: espacio reproducir / pausar (al final: repetir), flechas izquierda / derecha (o A / D)
retroceder / avanzar un frame (pausa la reproducción; manteniendo apretado sigue avanzando),
q / ESC salir.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # para poder importar `src` al correr el script directo

from src.tracker.kalman_filter import KalmanFilter  # noqa: E402
from src.utils.boxes import xyah_to_xyxy, xywh_to_xyxy, xyxy_to_xyah  # noqa: E402
from src.utils.mot_io import read_mot_file, read_seqinfo  # noqa: E402
from src.utils.player import play  # noqa: E402

VERDE, ROJO, GRIS, BLANCO, NARANJO = (0, 255, 0), (0, 0, 255), (210, 210, 210), (255, 255, 255), (0, 200, 255)
NEGRO = (0, 0, 0)
WINDOW = "Filtro de Kalman - verde: estimacion, rojo: deteccion"

# --------------------------------------------------------------- escenarios
def synthetic_scenario(n_frames, rng, noise_px, width=1280, height=720):
    """Caja con velocidad constante (en xyah) + observaciones ruidosas."""
    t = np.arange(n_frames)[:, None]
    true_xyah = np.array([120.0, 330.0, 0.4, 160.0]) + t * np.array([5.0, 0.6, 0.0, 0.25])
    noise = rng.normal(0.0, 1.0, true_xyah.shape) * [noise_px, noise_px, 0.02, noise_px]
    obs_xyah = true_xyah + noise

    def background(_frame_idx):
        return np.zeros((height, width, 3), dtype=np.uint8)

    return xyah_to_xyxy(true_xyah), xyah_to_xyxy(obs_xyah), background, None


def mot17_scenario(seq, track_id, rng, noise_px, max_frames):
    """Caja real de un peatón del GT de MOT17 + observaciones con ruido artificial."""
    seq_dir = REPO_ROOT / "data" / "MOT17" / "secuencias" / seq
    info = read_seqinfo(seq_dir)
    gt = read_mot_file(seq_dir / "gt" / "gt.txt")
    track = gt[gt[:, 1] == track_id]
    if len(track) == 0:
        sys.exit(f"No existe el id {track_id} en {seq}")
    track = track[np.argsort(track[:, 0])][:max_frames]

    frames = track[:, 0].astype(int)
    true_xyxy = xywh_to_xyxy(track[:, 2:6])
    true_xyah = xyxy_to_xyah(true_xyxy)
    noise = rng.normal(0.0, 1.0, true_xyah.shape) * [noise_px, noise_px, 0.02, noise_px]
    obs_xyxy = xyah_to_xyxy(true_xyah + noise)

    def background(frame_idx):
        img_path = info["img_dir"] / f"{frames[frame_idx]:06d}{info['img_ext']}"
        img = cv2.imread(str(img_path))
        if img is None:
            sys.exit(f"No se pudo leer {img_path}")
        return img

    labels = [f"{seq} frame {f}" for f in frames]  # número de frame real en la secuencia
    return true_xyxy, obs_xyxy, background, labels


# ------------------------------------------------------------------ filtro
def center_error(box_a, box_b):
    ca = np.array([(box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2])
    cb = np.array([(box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2])
    return float(np.linalg.norm(ca - cb))


def run_filter(true_xyxy, obs_xyxy, occ_ini, occ_fin):
    """Corre el Kalman sobre toda la trayectoria y guarda lo necesario para dibujar cada frame."""
    kf = KalmanFilter()
    mean, cov = kf.initiate(xyxy_to_xyah(obs_xyxy[0]))
    steps = []
    for k in range(len(true_xyxy)):
        occluded = occ_ini <= k <= occ_fin
        if k > 0:
            mean, cov = kf.predict(mean, cov)          # siempre se predice
            if not occluded:
                mean, cov = kf.update(mean, cov, xyxy_to_xyah(obs_xyxy[k]))  # se corrige si hay detección
        est_xyxy = xyah_to_xyxy(mean[:4])
        steps.append({"est": est_xyxy, "occluded": occluded,
                      "err_obs": center_error(obs_xyxy[k], true_xyxy[k]),
                      "err_kf": center_error(est_xyxy, true_xyxy[k])})
    return steps


# ------------------------------------------------------------------ dibujo
def draw_box(img, box, color, thickness):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def draw_text(img, lines):
    for i, (text, color) in enumerate(lines):
        y = 30 + 30 * i
        cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def render(k, step, true_box, obs_box, background, scale, label=None, status=None):
    """Imagen del frame k. status: texto de controles (solo en la ventana, no en el video guardado)."""
    img = background(k)

    def px(thickness):
        """Grosor a usar antes de redimensionar para que en pantalla mida `thickness` px."""
        return max(1, round(thickness / scale))

    # Caja real: gris claro con borde negro, visible sobre fondo oscuro y sobre la imagen real
    draw_box(img, true_box, NEGRO, px(4))
    draw_box(img, true_box, GRIS, px(2))
    if not step["occluded"]:
        draw_box(img, obs_box, ROJO, px(2))
    draw_box(img, step["est"], VERDE, px(2))
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    obs_text = "  -  " if step["occluded"] else f"{step['err_obs']:5.1f}"
    lines = [
        (f"frame {k}" + (f"  ({label})" if label else ""), BLANCO),
        ("verde: Kalman | rojo: deteccion | gris: real", BLANCO),
        (f"error deteccion: {obs_text} px   error Kalman: {step['err_kf']:5.1f} px", BLANCO),
    ]
    if step["occluded"]:
        lines.append(("OCLUSION (simulada): sin deteccion, solo prediccion", NARANJO))
    if status:
        lines.append((status, (200, 200, 200)))
    draw_text(img, lines)
    return img


# -------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["synthetic", "mot17"], default="synthetic")
    parser.add_argument("--seq", default="MOT17-09", help="carpeta en data/MOT17/secuencias/")
    parser.add_argument("--track-id", type=int, default=12,
                        help="id del peatón en el GT (el 12 de MOT17-09 camina rápido y está bien visible)")
    parser.add_argument("--frames", type=int, default=220, help="máximo de frames a mostrar")
    parser.add_argument("--noise", type=float, default=8.0, help="desv. estándar del ruido (px)")
    parser.add_argument("--occlusion", type=int, nargs=2, default=[100, 125], metavar=("INI", "FIN"),
                        help="rango de frames (de la trayectoria) sin detección; -1 -1 para desactivar")
    parser.add_argument("--scale", type=float, default=None, help="escala de la ventana")
    parser.add_argument("--delay", type=int, default=33, help="ms entre frames al reproducir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=None, help="guardar video .mp4")
    parser.add_argument("--no-window", action="store_true", help="no abrir ventana (solo guardar)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.mode == "synthetic":
        true_xyxy, obs_xyxy, background, labels = synthetic_scenario(args.frames, rng, args.noise)
        scale = args.scale or 1.0
    else:
        true_xyxy, obs_xyxy, background, labels = mot17_scenario(args.seq, args.track_id, rng, args.noise,
                                                                 args.frames)
        scale = args.scale or 0.6

    steps = run_filter(true_xyxy, obs_xyxy, *args.occlusion)
    n = len(steps)

    def frame_image(k, status=None):
        return render(k, steps[k], true_xyxy[k], obs_xyxy[k], background, scale,
                      labels[k] if labels else None, status)

    if args.save:
        first = frame_image(0)
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for k in range(n):
            writer.write(first if k == 0 else frame_image(k))
        writer.release()
        print(f"Video guardado en {args.save}")

    if not args.no_window:
        play(frame_image, n, WINDOW, args.delay)   # navegación con teclado (src/utils/player.py)

    # Resumen: error del centro respecto de la posición real
    errors_obs = [s["err_obs"] for s in steps if not s["occluded"]]
    errors_kf = [s["err_kf"] for s in steps if not s["occluded"]]
    errors_kf_occ = [s["err_kf"] for s in steps if s["occluded"]]
    print("Frames con detección:")
    print(f"  error medio detección: {np.mean(errors_obs):.2f} px")
    print(f"  error medio Kalman:    {np.mean(errors_kf):.2f} px")
    if errors_kf_occ:
        print(f"Oclusión simulada ({len(errors_kf_occ)} frames, solo predicción):")
        print(f"  error medio Kalman: {np.mean(errors_kf_occ):.2f} px | "
              f"al final de la oclusión: {errors_kf_occ[-1]:.2f} px")


if __name__ == "__main__":
    main()
