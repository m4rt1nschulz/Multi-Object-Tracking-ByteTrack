"""Experimentos de la Parte 3 en MOT17 half-val: corre configuraciones, evalúa con TrackEval y
guarda tabla (CSV) + figura (PNG) por experimento.

Experimentos (cada uno responde una pregunta):
    umbrales     ¿Qué tan sensible es cada método al umbral de detección τ_high? (Fig. 3 del paper)
                 SORT vs BYTE con τ_high = 0.2 ... 0.8
    tau_low      ¿Cuánto importa el umbral bajo de BYTE? τ_low = 0.01 ... 0.5 (τ_high = 0.6)
    componentes  ¿Cuánto aporta cada pieza? SORT, BYTE, + CMC, + apariencia, + ambas;
                 separando secuencias con cámara fija y con cámara en movimiento
    apariencia   ¿Qué peso darle a la apariencia? BYTE + apariencia con w (peso del IoU) variable
    segunda_asociacion  ¿Qué tracks deben participar en la 2ª asociación de BYTE y con qué IoU?
                 (el texto del paper es ambiguo): solo TRACKED vs también LOST, IoU 0.2 vs 0.5
    detalles     ¿Cuánto aporta cada decisión de implementación no descrita en el paper? Escalera
                 desde la lectura literal hasta la configuración final (+ Kalman alternativo)

Uso (desde la raíz del repo):
    uv run python scripts/experiments.py --exp umbrales
    uv run python scripts/experiments.py --exp all --source yolox_ablation
El tracking de cada configuración se vuelve a correr siempre (es rápido), así los números
corresponden al código actual; --reuse se salta las configuraciones que ya tienen resultados.
Las homografías (CMC) y los embeddings sí se toman de la caché (results/cache/).
Salida: results/experimentos/<source>/<exp>/{metricas.csv, <exp>.png, <config>/data/<SEQ>.txt}
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import evaluate_half_val, format_table  # noqa: E402
from src.pipeline import (ALL_SEQS, MOVING_CAMERA, SEQ_ROOT, build_tracker, get_embeddings,  # noqa: E402
                          get_homographies, track_sequence, write_mot_results)
from src.utils.sequence import MOTSequence  # noqa: E402
from src.utils.splits import half_val_frames  # noqa: E402

STATIC_CAMERA = [s for s in ALL_SEQS if s not in MOVING_CAMERA]
APP_MIN_SCORE = 0.1  # los embeddings se calculan para las detecciones con score >= 0.1

# Estilo de figuras (paleta de referencia: azul y naranja = categorías 1 y 2; tinta y grilla neutras)
COLORS = {"SORT": "#257de0", "BYTE": "#f47230"}
MARKERS = {"SORT": "o", "BYTE": "s"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ------------------------------------------------------------ configuraciones
def cfg(name, kind, **kw):
    return {"name": name, "kind": kind, "cmc": kw.pop("cmc", False), "appearance": kw.pop("appearance", False),
            "params": kw}


def experiment_configs(exp):
    if exp == "umbrales":
        return [cfg(f"{k}_th{t:.1f}", k, det_thresh=t) for k in ("sort", "byte")
                for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    if exp == "tau_low":
        return [cfg(f"byte_low{t:.2f}", "byte", low_thresh=t) for t in (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)]
    if exp == "componentes":
        return [cfg("sort", "sort"), cfg("byte", "byte"),
                cfg("sort_cmc", "sort", cmc=True), cfg("byte_cmc", "byte", cmc=True),
                cfg("byte_app", "byte", appearance=True),
                cfg("byte_cmc_app", "byte", cmc=True, appearance=True)]
    if exp == "apariencia":
        return [cfg("byte", "byte")] + [cfg(f"byte_app_w{w:.1f}", "byte", appearance=True, appearance_weight=w)
                                        for w in (0.3, 0.5, 0.7, 0.9)]
    if exp == "segunda_asociacion":
        return [cfg("sort", "sort"),
                cfg("byte_tracked_iou0.2", "byte", iou_threshold_low=0.2),
                cfg("byte_tracked_iou0.5", "byte"),
                cfg("byte_lost_iou0.2", "byte", second_assoc_lost=True, iou_threshold_low=0.2),
                cfg("byte_lost_iou0.5", "byte", second_assoc_lost=True)]
    if exp == "detalles":
        # Escalera: lectura literal del paper -> configuración final, un cambio a la vez
        literal = dict(second_assoc_lost=True, iou_threshold_low=0.2, new_track_thresh=0.6)
        return [cfg("1_literal", "byte", **literal),
                cfg("2_solo_tracked", "byte", **{**literal, "second_assoc_lost": False}),
                cfg("3_iou_baja_0.5", "byte", second_assoc_lost=False, new_track_thresh=0.6),
                cfg("4_nuevo_track_0.7", "byte"),
                cfg("5_kalman_vel_0.0025", "byte", kalman_std_vel=0.0025),
                cfg("sort_final", "sort"),
                cfg("sort_nuevo_track_0.6", "sort", new_track_thresh=0.6)]
    raise ValueError(exp)


# ------------------------------------------------------------------ corrida
def run_config(c, seqs, source, out_dir, reuse):
    data_dir = out_dir / c["name"] / "data"
    if reuse and all((data_dir / f"{s}.txt").exists() for s in seqs):
        print(f"  reutilizando {c['name']} (--reuse)")
        return
    print(f"  corriendo {c['name']} ...")
    min_score = APP_MIN_SCORE if c["appearance"] else 0.0
    for name in seqs:
        seq = MOTSequence(SEQ_ROOT / name)
        frames = half_val_frames(seq.num_frames)
        H = get_homographies(seq, frames, source) if c["cmc"] else None
        emb = get_embeddings(seq, frames, source, min_score) if c["appearance"] else None
        tracker = build_tracker(c["kind"], use_appearance=c["appearance"], **c["params"])
        rows = track_sequence(seq, tracker, source, "val_half", min_score=min_score,
                              homographies=H, embeddings=emb)
        write_mot_results(rows, data_dir / f"{name}.txt")


def run_experiment(exp, source, out_root, reuse):
    out_dir = out_root / exp
    configs = experiment_configs(exp)
    print(f"\n=== {exp} ({source}) ===")
    for c in configs:
        run_config(c, ALL_SEQS, source, out_dir, reuse)

    names = [c["name"] for c in configs]
    subsets = {"todas": ALL_SEQS}
    if exp == "componentes":
        subsets.update({"camara_fija": STATIC_CAMERA, "camara_movil": MOVING_CAMERA})

    rows, by_subset = [], {}
    for subset, seqs in subsets.items():
        res = evaluate_half_val(out_dir, names, seqs)
        by_subset[subset] = {n: res[n]["COMBINED_SEQ"] for n in names}
        print(f"\n[{subset}]\n" + format_table(res))
        rows += [{"subset": subset, "config": n, **{k: round(v, 2) for k, v in m.items()}}
                 for n, m in by_subset[subset].items()]

    with open(out_dir / "metricas.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = PLOTS[exp](by_subset, source)
    fig.savefig(out_dir / f"{exp}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nGuardado: {out_dir / 'metricas.csv'} y {out_dir / f'{exp}.png'}")


# ----------------------------------------------------------------- figuras
def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2)


def plot_umbrales(by_subset, source):
    res = by_subset["todas"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axes, ("MOTA", "IDF1")):
        for kind in ("SORT", "BYTE"):
            xs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
            ys = [res[f"{kind.lower()}_th{t:.1f}"][metric] for t in xs]
            ax.plot(xs, ys, color=COLORS[kind], marker=MARKERS[kind], markersize=7, linewidth=2, label=kind)
            ax.annotate(kind, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
        style(ax, "umbral de detección τ_high", metric)
        ax.set_title(metric, color=INK, loc="left")
    axes[0].legend(frameon=False)
    fig.suptitle(f"SORT vs BYTE según τ_high — MOT17 half-val ({source})", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_tau_low(by_subset, source):
    res = by_subset["todas"]
    xs = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, metric in zip(axes, ("MOTA", "IDF1", "IDs")):
        ys = [res[f"byte_low{t:.2f}"][metric] for t in xs]
        ax.plot(xs, ys, color=COLORS["BYTE"], marker=MARKERS["BYTE"], markersize=7, linewidth=2)
        style(ax, "umbral bajo τ_low", metric)
        ax.set_title(metric, color=INK, loc="left")
    fig.suptitle(f"BYTE (τ_high = 0.6) según τ_low — MOT17 half-val ({source})", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _hbars(ax, labels, values, fmt):
    y = range(len(labels))
    ax.barh(list(y), values, color=COLORS["SORT"], height=0.6)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:{fmt}}", va="center", color=INK, fontsize=8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()


def plot_componentes(by_subset, source):
    labels = {"sort": "SORT", "byte": "BYTE", "sort_cmc": "SORT + CMC", "byte_cmc": "BYTE + CMC",
              "byte_app": "BYTE + apariencia", "byte_cmc_app": "BYTE + CMC + apariencia"}
    names = list(labels)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for col, (subset, title) in enumerate((("camara_fija", "Cámara fija (02, 04, 09)"),
                                           ("camara_movil", "Cámara en movimiento (05, 10, 11, 13)"))):
        res = by_subset[subset]
        for row, (metric, fmt) in enumerate((("IDF1", ".1f"), ("IDs", "d"))):
            ax = axes[row, col]
            _hbars(ax, [labels[n] for n in names], [res[n][metric] for n in names], fmt)
            style(ax, metric, "")
            ax.grid(axis="y", visible=False)
            if row == 0:
                ax.set_title(title, color=INK, loc="left")
    fig.suptitle(f"Aporte de cada componente — MOT17 half-val ({source})", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_apariencia(by_subset, source):
    res = by_subset["todas"]
    ws = [0.3, 0.5, 0.7, 0.9, 1.0]  # w = 1.0: solo IoU (BYTE base)
    keys = [f"byte_app_w{w:.1f}" for w in ws[:-1]] + ["byte"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, metric in zip(axes, ("IDF1", "IDs")):
        ax.plot(ws, [res[k][metric] for k in keys], color=COLORS["BYTE"], marker=MARKERS["BYTE"],
                markersize=7, linewidth=2)
        style(ax, "peso del IoU w (1.0 = sin apariencia)", metric)
        ax.set_title(metric, color=INK, loc="left")
    fig.suptitle(f"BYTE + apariencia según el peso w — MOT17 half-val ({source})", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_segunda_asociacion(by_subset, source):
    labels = {"sort": "SORT (sin 2ª asociación)",
              "byte_tracked_iou0.2": "BYTE: solo TRACKED, IoU 0.2",
              "byte_tracked_iou0.5": "BYTE: solo TRACKED, IoU 0.5",
              "byte_lost_iou0.2": "BYTE: + LOST, IoU 0.2",
              "byte_lost_iou0.5": "BYTE: + LOST, IoU 0.5"}
    res = by_subset["todas"]
    names = list(labels)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, (metric, fmt) in zip(axes, (("MOTA", ".1f"), ("IDF1", ".1f"), ("FP", "d"))):
        _hbars(ax, [labels[n] for n in names], [res[n][metric] for n in names], fmt)
        style(ax, metric, "")
        ax.grid(axis="y", visible=False)
        ax.set_title(metric, color=INK, loc="left")
    fig.suptitle(f"¿Qué tracks entran a la 2ª asociación de BYTE? — MOT17 half-val ({source})",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_detalles(by_subset, source):
    labels = {"1_literal": "1. Lectura literal del paper",
              "2_solo_tracked": "2. + 2ª asociación solo TRACKED",
              "3_iou_baja_0.5": "3. + IoU 2ª asociación 0.5",
              "4_nuevo_track_0.7": "4. + crear track con score ≥ 0.7 (final)",
              "5_kalman_vel_0.0025": "(final con Kalman std_vel 0.0025)",
              "sort_final": "SORT (final)",
              "sort_nuevo_track_0.6": "SORT con crear track ≥ 0.6"}
    res = by_subset["todas"]
    names = list(labels)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (metric, fmt) in zip(axes, (("MOTA", ".1f"), ("IDF1", ".1f"), ("IDs", "d"))):
        _hbars(ax, [labels[n] for n in names], [res[n][metric] for n in names], fmt)
        style(ax, metric, "")
        ax.grid(axis="y", visible=False)
        ax.set_title(metric, color=INK, loc="left")
    fig.suptitle(f"Del texto del paper a la implementación final — MOT17 half-val ({source})",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


PLOTS = {"umbrales": plot_umbrales, "tau_low": plot_tau_low, "componentes": plot_componentes,
         "apariencia": plot_apariencia, "segunda_asociacion": plot_segunda_asociacion,
         "detalles": plot_detalles}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", default=["all"], choices=["all", *PLOTS])
    parser.add_argument("--source", default="yolox_ablation", help="detector: yolox_ablation, frcnn, ...")
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "experimentos"))
    parser.add_argument("--reuse", action="store_true",
                        help="no volver a correr las configuraciones que ya tienen resultados (más rápido, "
                             "pero solo es válido si el código del tracker no cambió)")
    args = parser.parse_args()

    out_root = Path(args.out) / args.source
    for exp in (list(PLOTS) if args.exp == ["all"] else args.exp):
        run_experiment(exp, args.source, out_root, args.reuse)


if __name__ == "__main__":
    main()
