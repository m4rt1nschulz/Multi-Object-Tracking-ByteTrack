"""Genera las tablas LaTeX del informe desde los CSV de results/ (ningún número escrito a mano).

Uso:
    uv run python scripts/make_tables.py          # escribe informe/tablas/*.tex

Fuentes:
    results/experimentos/yolox_ablation/<experimento>/metricas.csv   (scripts/experiments.py)
    results/experimentos/yolox_ablation/componentes/<config>/data/   (resultados por secuencia, se
                                                                      evalúan con TrackEval; no
                                                                      se reescribe metricas.csv)
    results/cmc/cmc.csv                                              (scripts/plot_cmc_example.py --mode stats)
    results/video_propio/entrada_die_01_cruces.csv                   (scripts/track_video.py --events)
Únicas excepciones, declaradas en cada tabla:
    - valores del paper: Tabla 2 de Zhang et al. (2022), MOT17 half-val sin interpolación;
    - conteo real del video propio: contado a mano mirando el video.
Los valores propios se muestran con 2 decimales, tal como quedan en los metricas.csv.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_half_val  # noqa: E402
from src.pipeline import MOVING_CAMERA  # noqa: E402

EXP = ROOT / "results" / "experimentos" / "yolox_ablation"
CMC_IOU = ROOT / "results" / "cmc" / "cmc.csv"
EVENTOS = ROOT / "results" / "video_propio" / "entrada_die_01_cruces.csv"
OUT = ROOT / "informe" / "tablas"

PAPER = {"SORT": (74.6, 76.9, 291), "BYTE": (76.6, 79.3, 159)}   # MOTA, IDF1, IDs (Tabla 2 del paper)
CONTEO_REAL = {"in": 4, "out": 1}                                   # conteo manual del video propio


def leer(experimento, subset="todas"):
    """{config: fila} de un metricas.csv, solo para el subconjunto de secuencias pedido."""
    with open(EXP / experimento / "metricas.csv", newline="") as f:
        return {r["config"]: r for r in csv.DictReader(f) if r["subset"] == subset}


def num(valor, decimales=2):
    """Número con coma decimal, como en el resto del informe."""
    return f"{float(valor):.{decimales}f}".replace(".", ",")


def metricas(fila, columnas):
    return [fila[c] if c in ("IDs", "FP", "FN") else num(fila[c]) for c in columnas]


def tabla(encabezado, filas, caption, label, columnas=None, ancho=False, letra="\\small"):
    """Entorno table (o table* si ancho) con booktabs. filas: listas de celdas o '\\midrule'."""
    entorno = "table*" if ancho else "table"
    n = len(filas[0]) if filas and filas[0] != "\\midrule" else len(encabezado)
    lineas = ["% Generado por scripts/make_tables.py: no editar a mano",
              f"\\begin{{{entorno}}}[t]", "\\centering", letra,
              f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              f"\\begin{{tabular}}{{{columnas or 'l' + 'r' * (n - 1)}}}", "\\toprule"]
    lineas += encabezado if isinstance(encabezado[0], str) and encabezado[0].startswith("\\") else \
        [" & ".join(encabezado) + " \\\\"]
    lineas.append("\\midrule")
    lineas += [f if f == "\\midrule" else " & ".join(f) + " \\\\" for f in filas]
    lineas += ["\\bottomrule", "\\end{tabular}", f"\\end{{{entorno}}}"]
    return "\n".join(lineas) + "\n"


def horizontal(columnas, filas, caption, label):
    """Tabla con los valores del parámetro en las columnas (ocupa menos alto en una columna del paper).
    filas: (nombre, celdas) o '\\midrule'."""
    lineas = ["% Generado por scripts/make_tables.py: no editar a mano", "\\begin{table}[t]", "\\centering",
              "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              f"\\begin{{tabular}}{{l{'r' * (len(columnas) - 1)}}}", "\\toprule",
              " & ".join(columnas) + " \\\\", "\\midrule"]
    lineas += [f if f == "\\midrule" else " & ".join([f[0]] + f[1]) + " \\\\" for f in filas]
    lineas += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lineas) + "\n"


def t_reproduccion():
    c = leer("componentes")
    filas = []
    for nombre in ("SORT", "BYTE"):
        mota, idf1, ids = PAPER[nombre]
        filas.append([f"{nombre} (paper)", num(mota, 1), num(idf1, 1), "--", str(ids)])
        filas.append([f"\\textbf{{{nombre} (propio)}}"] + metricas(c[nombre.lower()], ["MOTA", "IDF1", "HOTA", "IDs"]))
    return tabla(["Método", "MOTA$\\uparrow$", "IDF1$\\uparrow$", "HOTA$\\uparrow$", "IDs$\\downarrow$"], filas,
                 "Reproducción en MOT17 \\emph{half-val} (mismas detecciones YOLOX, pesos de \\emph{ablation}). "
                 "Paper: Tabla 2 de \\cite{zhang2022bytetrack}, sin interpolación; no reporta HOTA.", "tab:reproduccion")


def t_escalera():
    d = leer("detalles")
    pasos = [("1_literal", "1. Lectura literal"), ("2_solo_tracked", "2. 2ª asoc. solo TRACKED"),
             ("3_iou_baja_0.5", "3. + IoU 2ª asoc. $\\geq 0{,}5$"), ("4_nuevo_track_0.7", "4. + crear con $s \\geq 0{,}7$"),
             ("5_kalman_vel_0.0025", "4 con $\\sigma_v = 0{,}0025$")]
    filas = [[nombre] + metricas(d[cfg], ["MOTA", "IDF1", "IDs", "FP"]) for cfg, nombre in pasos]
    return tabla(["Configuración de BYTE", "MOTA", "IDF1", "IDs", "FP"], filas,
                 "Escalera de decisiones de BYTE, desde la lectura literal del paper hasta la configuración final "
                 "(experimento \\texttt{detalles}).", "tab:escalera", letra="\\footnotesize")


def t_segunda():
    s = leer("segunda_asociacion")
    nombres = [("sort", "SORT"), ("byte_tracked_iou0.2", "TRACKED, IoU 0,2"), ("byte_tracked_iou0.5", "TRACKED, IoU 0,5 (final)"),
               ("byte_lost_iou0.2", "TRACKED + LOST, IoU 0,2"), ("byte_lost_iou0.5", "TRACKED + LOST, IoU 0,5")]
    filas = [[n] + metricas(s[c], ["MOTA", "IDF1", "IDs", "FP"]) for c, n in nombres]
    return tabla(["Tracks en la 2ª asociación", "MOTA", "IDF1", "IDs", "FP"], filas,
                 "Qué tracks participan en la 2ª asociación de BYTE y con qué umbral de IoU.", "tab:segunda",
                 letra="\\footnotesize")


def t_umbrales():
    u = leer("umbrales")
    ths = ("0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8")
    filas = []
    for metrica in ("MOTA", "IDF1"):
        if filas:
            filas.append("\\midrule")
        for k in ("sort", "byte"):
            filas.append((f"{metrica} {k.upper()}", [num(u[f"{k}_th{th}"][metrica]) for th in ths]))
    return horizontal(["$\\tau_{\\text{high}}$"] + [num(th, 1) for th in ths], filas,
                      "Sensibilidad a $\\tau_{\\text{high}}$ ($\\tau_{\\text{low}} = 0{,}1$).", "tab:umbrales")


def t_tau_low():
    t = leer("tau_low")
    filas = [(m, [metricas(t[c], [m])[0] for c in t]) for m in ("MOTA", "IDF1", "IDs", "FP", "FN")]
    return horizontal(["$\\tau_{\\text{low}}$"] + [num(c.removeprefix("byte_low"), 2) for c in t], filas,
                      "Sensibilidad de BYTE a $\\tau_{\\text{low}}$ ($\\tau_{\\text{high}} = 0{,}6$).", "tab:taulow")


def t_componentes():
    tod, fij, mov = leer("componentes"), leer("componentes", "camara_fija"), leer("componentes", "camara_movil")
    nombres = [("sort", "SORT"), ("byte", "BYTE"), ("sort_cmc", "SORT + CMC"), ("byte_cmc", "BYTE + CMC"),
               ("byte_app", "BYTE + apariencia"), ("byte_cmc_app", "BYTE + CMC + apariencia")]
    filas = [[n] + metricas(tod[c], ["MOTA", "IDF1", "HOTA", "IDs"]) + metricas(fij[c], ["IDF1", "IDs"])
             + metricas(mov[c], ["IDF1", "IDs"]) for c, n in nombres]
    enc = ["\\multirow{2}{*}{Configuración} & \\multicolumn{4}{c}{Todas (7 secuencias)} & "
           "\\multicolumn{2}{c}{Cámara fija (3)} & \\multicolumn{2}{c}{Cámara móvil (4)} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
           " & MOTA & IDF1 & HOTA & IDs & IDF1 & IDs & IDF1 & IDs \\\\"]
    return tabla(enc, filas, "Aporte de la compensación del movimiento de cámara (CMC) y de la apariencia "
                 "(experimento \\texttt{componentes}). Cámara fija: MOT17-02, 04 y 09; móvil: 05, 10, 11 y 13.",
                 "tab:componentes", ancho=True)


def t_cmc_secuencias():
    """BYTE vs BYTE + CMC en cada secuencia con cámara móvil: IDF1, IDs e IoU predicción-detección."""
    res = evaluate_half_val(EXP / "componentes", ["byte", "byte_cmc"], MOVING_CAMERA)
    with open(CMC_IOU, newline="", encoding="utf-8") as f:
        iou = {r["seq"]: r for r in csv.DictReader(f)}
    filas = []
    for seq in MOVING_CAMERA:
        sin, con = res["byte"][seq], res["byte_cmc"][seq]
        filas.append([seq, f"{num(sin['IDF1'], 1)} $\\to$ {num(con['IDF1'], 1)}",
                      f"{sin['IDs']} $\\to$ {con['IDs']}",
                      f"{num(iou[seq]['iou_sin_cmc'], 3)} $\\to$ {num(iou[seq]['iou_con_cmc'], 3)}"])
    return tabla(["Secuencia", "IDF1", "IDs", "IoU pred.--det."], filas,
                 "BYTE $\\to$ BYTE + CMC en las secuencias con cámara móvil. IoU pred.--det.: IoU medio entre "
                 "la predicción del Kalman y la detección asociada.", "tab:cmcseq", columnas="lccc")


def t_apariencia():
    a = leer("apariencia")
    configs = ["byte"] + [c for c in a if c != "byte"]
    columnas = ["BYTE", "sin apariencia"] + [f"$w = {num(c.removeprefix('byte_app_w'), 1).replace(',', '{,}')}$"
                                             for c in configs[1:]]
    filas = [(m, [metricas(a[c], [m])[0] for c in configs]) for m in ("MOTA", "IDF1", "HOTA", "IDs")]
    return horizontal(columnas, filas, "Peso $w$ del IoU en el costo combinado $w(1-\\mathrm{IoU}) + (1-w)\\,d_{\\cos}$.",
                      "tab:apariencia")


def t_conteo():
    with open(EVENTOS, newline="") as f:
        eventos = Counter((r["tracker"], r["direccion"]) for r in csv.DictReader(f))
    filas = [["Real (conteo manual)", str(sum(CONTEO_REAL.values())), str(CONTEO_REAL["in"]), str(CONTEO_REAL["out"])]]
    for t in ("byte", "sort"):
        filas.append([t.upper(), str(eventos[(t, "in")] + eventos[(t, "out")]), str(eventos[(t, "in")]), str(eventos[(t, "out")])])
    return tabla(["Método", "Cruces", "Entran", "Salen"], filas,
                 "Conteo de cruces en el video propio (30 s, entrada del DIE).", "tab:conteo")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for nombre, f in [("reproduccion", t_reproduccion), ("escalera", t_escalera), ("segunda", t_segunda),
                      ("umbrales", t_umbrales), ("tau_low", t_tau_low), ("componentes", t_componentes),
                      ("cmc_secuencias", t_cmc_secuencias), ("apariencia", t_apariencia), ("conteo", t_conteo)]:
        (OUT / f"{nombre}.tex").write_text(f(), encoding="utf-8")
        print(f"informe/tablas/{nombre}.tex")


if __name__ == "__main__":
    main()
