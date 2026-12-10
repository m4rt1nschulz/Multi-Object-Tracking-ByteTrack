"""Diagramas para la presentación y el informe (matplotlib -> PNG y PDF en results/figuras/diagramas/).

    pipeline  bloques del sistema completo: detector -> tracker (CMC, Kalman, asociación, ciclo de
              vida) -> tracks -> evaluación / conteo. Azul = implementación propia, gris = terceros.
    byte      la asociación en dos etapas de BYTE (qué detecciones y qué tracks entran a cada una).
    embedder  el término de apariencia paso a paso, con un recorte REAL de MOT17-09 y su embedding.
    cmc       la compensación del movimiento de cámara paso a paso, con frames REALES de MOT17-10.

Uso (desde la raíz del repo):
    uv run python scripts/make_diagrams.py              # todos
    uv run python scripts/make_diagrams.py --only byte
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUT_DIR = REPO_ROOT / "results" / "figuras" / "diagramas"
INK, INK_2 = "#191919", "#555555"
STYLES = {   # relleno, borde
    "propio": ("#dbe9fb", "#257de0"),
    "terceros": ("#ececec", "#8a8a8a"),
    "dato": ("#ffffff", "#555555"),
    "descarte": ("#fde3d6", "#f47230"),
}


# ------------------------------------------------------------------ helpers
def new_canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, kind="propio", size=10, bold=False):
    """Caja redondeada con texto centrado; (x, y) = esquina inferior izquierda."""
    fill, edge = STYLES[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)
    return (x, y, w, h)


def arrow(ax, p0, p1, text=None, color=INK_2, size=8.5, offset=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, color=color, linewidth=1.4))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + offset[0], (p0[1] + p1[1]) / 2 + offset[1], text, ha="center",
                va="bottom", fontsize=size, color=INK_2)


def legend(ax, x, y, kinds):
    labels = {"propio": "implementación propia", "terceros": "terceros (librería / modelo)",
              "dato": "datos", "descarte": "se descarta"}
    for i, k in enumerate(kinds):
        fill, edge = STYLES[k]
        ax.add_patch(FancyBboxPatch((x + i * 3.2, y), 0.35, 0.25, boxstyle="round,pad=0.01",
                                    facecolor=fill, edgecolor=edge, linewidth=1.4))
        ax.text(x + i * 3.2 + 0.5, y + 0.12, labels[k], va="center", fontsize=8.5, color=INK_2)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado {OUT_DIR / name}.png/.pdf")


# ------------------------------------------------------------------ diagramas
def diagram_pipeline():
    fig, ax = new_canvas(16, 6.2)
    box(ax, 0.2, 2.6, 1.7, 1.0, "Video /\nimágenes", "dato")
    box(ax, 2.4, 2.6, 2.0, 1.0, "Detector\nYOLOX (MOT17)\nYOLO11 (videos)", "terceros", size=9)
    arrow(ax, (1.9, 3.1), (2.4, 3.1))
    box(ax, 4.9, 2.6, 1.8, 1.0, "Detecciones\n(N, 5)\nx1,y1,x2,y2,score", "dato", size=8.5)
    arrow(ax, (4.4, 3.1), (4.9, 3.1))

    # tracker (grupo)
    ax.add_patch(FancyBboxPatch((7.1, 1.0), 5.6, 4.3, boxstyle="round,pad=0.02,rounding_size=0.2",
                                facecolor="#f4f8fe", edgecolor="#257de0", linewidth=1.2, linestyle="--"))
    ax.text(9.9, 5.0, "Tracker SORT / BYTE (por frame)", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    box(ax, 7.4, 3.9, 2.4, 0.75, "0. CMC (opcional)\nhomografía H", "propio", size=8.5)
    box(ax, 10.1, 3.9, 2.3, 0.75, "1. Kalman: predecir\ncada track", "propio", size=8.5)
    box(ax, 7.4, 2.45, 5.0, 1.05, "2. Asociación: IoU + húngaro (scipy)\nBYTE: 1ª con D_high (+ apariencia)\n"
        "2ª con D_low (solo IoU)", "propio", size=8.5)
    box(ax, 7.4, 1.25, 5.0, 0.85, "3. Ciclo de vida: actualizar (Kalman), perdidos,\nborrar (> 30 frames), crear nuevos",
        "propio", size=8.5)
    arrow(ax, (9.8, 4.27), (10.1, 4.27))
    arrow(ax, (11.25, 3.9), (11.25, 3.5))
    arrow(ax, (9.9, 2.45), (9.9, 2.1))
    arrow(ax, (6.7, 3.1), (7.4, 3.0))
    box(ax, 5.0, 0.9, 1.7, 0.8, "Embedder\nResNet-18", "terceros", size=8.5)
    arrow(ax, (6.7, 1.3), (7.4, 2.6), "apariencia", offset=(-0.35, 0.05))

    box(ax, 13.1, 2.6, 1.6, 1.0, "Tracks\n(K, 6)\ncon id", "dato", size=9)
    arrow(ax, (12.7, 3.1), (13.1, 3.1))
    box(ax, 13.1, 4.3, 2.7, 0.9, "Evaluación TrackEval\nMOTA / IDF1 / HOTA", "terceros", size=8.5)
    box(ax, 13.1, 1.0, 2.7, 0.9, "Contador de cruces\nde línea", "propio", size=8.5)
    arrow(ax, (13.9, 3.6), (14.2, 4.3))
    arrow(ax, (13.9, 2.6), (14.2, 1.9))
    legend(ax, 0.3, 0.3, ["propio", "terceros", "dato"])
    save(fig, "pipeline")


def diagram_byte():
    fig, ax = new_canvas(15, 7.6)
    ax.text(0.2, 7.25, "BYTE: asociación en dos etapas (en cada frame)", fontsize=11, fontweight="bold", color=INK)
    ax.text(0.2, 6.45, "detecciones, separadas por score:", fontsize=9, color=INK_2)
    box(ax, 0.2, 5.3, 3.0, 0.9, "D_high\nscore > τ_high = 0,6", "dato", size=9)
    box(ax, 0.2, 3.0, 3.0, 0.9, "D_low\n0,1 < score ≤ 0,6", "dato", size=9)
    box(ax, 0.2, 1.4, 3.0, 0.7, "score ≤ 0,1", "descarte", size=9)
    box(ax, 4.2, 6.0, 3.6, 0.75, "Todos los tracks predichos\n(TRACKED, LOST y NEW)", "dato", size=8.5)

    box(ax, 4.2, 4.5, 3.6, 1.2, "1ª asociación\nIoU ≥ 0,2 (+ apariencia)\nhúngaro", "propio", size=9, bold=True)
    arrow(ax, (3.2, 5.75), (4.2, 5.2))
    arrow(ax, (6.0, 6.0), (6.0, 5.7))
    box(ax, 9.0, 5.1, 2.6, 0.7, "pares → actualizar\nKalman (TRACKED)", "propio", size=8.5)
    arrow(ax, (7.8, 5.3), (9.0, 5.45))

    box(ax, 4.2, 2.6, 3.6, 1.2, "2ª asociación\nsolo IoU ≥ 0,5\nhúngaro", "propio", size=9, bold=True)
    arrow(ax, (3.2, 3.45), (4.2, 3.2))
    arrow(ax, (6.0, 4.5), (6.0, 3.8), "tracks sobrantes que\nvenían TRACKED", offset=(1.15, -0.2))
    box(ax, 9.0, 3.2, 2.6, 0.7, "pares → actualizar\n(persona ocluida)", "propio", size=8.5)
    arrow(ax, (7.8, 3.3), (9.0, 3.55))

    box(ax, 9.0, 1.8, 2.6, 0.7, "D_low sobrantes:\nfondo, se descartan", "descarte", size=8.5)
    arrow(ax, (7.2, 2.6), (9.0, 2.15))
    box(ax, 4.2, 0.45, 4.4, 1.15, "tracks que quedan sin detección (los LOST/NEW\nsobrantes de la 1ª y los de la 2ª):\n"
        "TRACKED → LOST, NEW → borrar, LOST > 30 frames → borrar", "propio", size=8)
    arrow(ax, (5.2, 2.6), (5.2, 1.6))
    box(ax, 12.0, 4.4, 2.8, 0.95, "score ≥ 0,7 → track NUEVO\n(si no, se descarta)", "propio", size=8.5)
    arrow(ax, (7.8, 4.8), (12.0, 4.85), "D_high sobrantes", offset=(0.6, 0.05))
    ax.text(12.0, 3.4, "SORT = solo la 1ª asociación:\ndescarta todas las D_low", fontsize=9, color=INK_2,
            style="italic")
    legend(ax, 6.6, 7.15, ["propio", "dato", "descarte"])
    save(fig, "byte")


def diagram_embedder():
    import cv2
    from src.appearance.embedder import AppearanceEmbedder
    from src.utils.sequence import MOTSequence
    from src.pipeline import SEQ_ROOT

    seq = MOTSequence(SEQ_ROOT / "MOT17-09")
    img = seq.image(250)
    gt = seq.gt(250)
    gt = gt[gt[:, 5] >= 0.9]
    b = gt[np.argmax(gt[:, 3] - gt[:, 1])]                              # la persona más grande
    x1, y1, x2, y2 = (int(v) for v in b[:4])
    emb = AppearanceEmbedder("resnet18")(img, b[None, :4])[0]
    crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop, (128, 256))
    context = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cv2.rectangle(context, (x1, y1), (x2, y2), (37, 125, 224), 8)

    fig, ax = new_canvas(16, 5.4)

    def picture(rgb, x, y, w, h, title):
        ins = ax.inset_axes([x, y, w, h], transform=ax.transData)
        ins.imshow(rgb)
        ins.axis("off")
        ax.text(x + w / 2, y - 0.25, title, ha="center", va="top", fontsize=8.5, color=INK_2)

    picture(context, 0.1, 1.6, 2.9, 1.65, "frame + caja detectada")
    arrow(ax, (3.05, 2.4), (3.5, 2.4))
    picture(crop, 3.6, 1.2, 1.0, 2.4, "1. recorte")
    arrow(ax, (4.7, 2.4), (5.1, 2.4))
    picture(resized, 5.2, 1.2, 1.0, 2.4, "2. 256 × 128\n+ normalizar (ImageNet)")
    arrow(ax, (6.3, 2.4), (6.8, 2.4))
    for i, h in enumerate([2.6, 2.2, 1.8, 1.4, 1.0]):                    # capas de la red
        ax.add_patch(FancyBboxPatch((6.9 + i * 0.32, 2.4 - h / 2), 0.25, h, boxstyle="round,pad=0.01",
                                    facecolor=STYLES["terceros"][0], edgecolor=STYLES["terceros"][1]))
    ax.add_patch(FancyBboxPatch((8.55, 1.85), 0.3, 1.1, boxstyle="round,pad=0.01", facecolor="#ffffff",
                                edgecolor="#f47230", linestyle="--"))
    ax.text(8.7, 1.65, "fc\nquitada", ha="center", va="top", fontsize=7.5, color="#f47230")
    ax.text(8.25, 0.95, "3. ResNet-18 (ImageNet,\ntorchvision) sin la última capa", ha="center", va="top",
            fontsize=8.5, color=INK_2)
    arrow(ax, (9.0, 2.4), (9.4, 2.4))
    strip = ax.inset_axes([9.5, 2.25, 2.2, 0.3], transform=ax.transData)
    strip.imshow(emb[None, :128], aspect="auto", cmap="Blues")
    strip.set_xticks([])
    strip.set_yticks([])
    ax.text(10.6, 1.95, "4. embedding: 512 valores, norma 1\n(primeros 128 mostrados)", ha="center", va="top",
            fontsize=8.5, color=INK_2)
    arrow(ax, (11.8, 2.4), (12.2, 2.4))
    box(ax, 12.3, 3.3, 3.5, 1.0, "track: promedio móvil\nf ← norm(0,9·f + 0,1·nuevo)", "propio", size=8.5)
    box(ax, 12.3, 1.9, 3.5, 1.0, "5. similitud coseno\nsim = f_track · f_det", "propio", size=8.5)
    box(ax, 12.3, 0.35, 3.5, 1.15, "6. costo del húngaro (1ª asociación)\nw·(1 − IoU) + (1 − w)·(1 − sim)\n"
        "válido solo si IoU ≥ 0,2", "propio", size=8.2)
    arrow(ax, (14.05, 3.3), (14.05, 2.9))
    arrow(ax, (14.05, 1.9), (14.05, 1.5))
    ax.text(0.1, 5.0, "Término de apariencia: de una detección a su costo en la asociación", fontsize=11,
            fontweight="bold", color=INK)
    legend(ax, 0.2, 0.25, ["propio", "terceros"])
    save(fig, "embedder")


def diagram_cmc():
    import cv2
    from src.cmc.camera_motion import CameraMotionEstimator
    from src.utils.sequence import MOTSequence
    from src.pipeline import SEQ_ROOT

    seq = MOTSequence(SEQ_ROOT / "MOT17-10")
    f0, f1 = 559, 564
    img0, img1 = seq.image(f0), seq.image(f1)
    d0 = seq.detections(f0, min_score=0.3)[:, :4]
    d1 = seq.detections(f1, min_score=0.3)[:, :4]
    est = CameraMotionEstimator()
    est.estimate(img0, d0)
    H = est.estimate(img1, d1)
    m = est.last_match
    vis1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    for x1, y1, x2, y2 in d1.astype(int):
        cv2.rectangle(vis1, (x1, y1), (x2, y2), (150, 150, 150), -1)      # personas enmascaradas
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(m["inliers"]))[:300]:
        color = (0, 184, 148) if m["inliers"][i] else (236, 70, 71)
        a, b = tuple(int(v) for v in m["src"][i]), tuple(int(v) for v in m["dst"][i])
        cv2.arrowedLine(vis1, a, b, color, 4, tipLength=0.4)

    fig, ax = new_canvas(16, 5.6)

    def picture(rgb, x, y, w, h, title):
        ins = ax.inset_axes([x, y, w, h], transform=ax.transData)
        ins.imshow(rgb)
        ins.axis("off")
        ax.text(x + w / 2, y - 0.2, title, ha="center", va="top", fontsize=8.5, color=INK_2)

    picture(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB), 0.1, 2.9, 2.6, 1.46, f"frame t−1 ({f0})")
    picture(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), 0.1, 0.8, 2.6, 1.46, f"frame t ({f1})")
    arrow(ax, (2.8, 2.6), (3.3, 2.6))
    picture(vis1, 3.4, 1.6, 3.4, 1.9, "1–3. puntos ORB del fondo (personas tapadas),\n"
            "emparejados; RANSAC: verde = acepta, rojo = descarta")
    arrow(ax, (6.9, 2.6), (7.4, 2.6))
    Htxt = "\n".join("  ".join(f"{v:7.3f}" for v in row) for row in H)
    box(ax, 7.5, 1.85, 2.6, 1.5, "4. homografía H (3×3)\n" + Htxt, "propio", size=7.5)
    arrow(ax, (10.2, 2.6), (10.7, 2.6))
    box(ax, 10.8, 1.75, 2.6, 1.7, "5. warp_state\ncentro: con H\nvelocidad, alto y\ncovarianza: con el\n"
        "jacobiano J de H", "propio", size=8.2)
    arrow(ax, (13.5, 2.6), (13.9, 2.6))
    box(ax, 14.0, 1.95, 1.9, 1.3, "6. Kalman\npredict()\n(en coordenadas\ndel frame t)", "propio", size=8.2)
    ax.text(0.1, 5.15, "Compensación del movimiento de cámara (CMC), antes de predecir cada frame", fontsize=11,
            fontweight="bold", color=INK)
    ax.text(3.4, 0.55, "ORB, emparejamiento y RANSAC: OpenCV (terceros). Estimador, máscara de personas y "
            "transformación del estado: propios.", fontsize=8.5, color=INK_2)
    legend(ax, 0.2, 0.05, ["propio"])
    save(fig, "cmc")


DIAGRAMS = {"pipeline": diagram_pipeline, "byte": diagram_byte, "embedder": diagram_embedder, "cmc": diagram_cmc}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=list(DIAGRAMS), default=None)
    args = parser.parse_args()
    for name, fn in DIAGRAMS.items():
        if args.only in (None, name):
            fn()


if __name__ == "__main__":
    main()
