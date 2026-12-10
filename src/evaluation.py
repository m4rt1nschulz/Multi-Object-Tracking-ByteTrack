"""Evaluación en MOT17 half-val con TrackEval (MOTA, IDF1, HOTA, IDs).

TrackEval (third_party/TrackEval, código de terceros sin modificar) se importa agregando su
carpeta al sys.path. Usa alias de numpy eliminados en numpy >= 1.24 (np.float, np.int, np.bool),
que se recrean aquí sin tocar su código.
"""

import sys
from pathlib import Path

import numpy as np

from src.utils.mot_io import read_mot_file, read_seqinfo
from src.utils.splits import half_val_frames

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKEVAL_DIR = REPO_ROOT / "third_party" / "TrackEval"
SEQ_ROOT = REPO_ROOT / "data" / "MOT17" / "secuencias"


def _import_trackeval():
    if not (TRACKEVAL_DIR / "trackeval").exists():
        sys.exit("Falta TrackEval (código de terceros). Desde la raíz del repo ejecuta:\n"
                 "  git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval")
    for alias, tipo in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, tipo)
    if str(TRACKEVAL_DIR) not in sys.path:
        sys.path.insert(0, str(TRACKEVAL_DIR))
    import trackeval
    return trackeval


def prepare_half_val_gt(seqs, gt_dir):
    """GT de la mitad de validación (frames N//2+2 .. N, renumerados desde 1) en
    gt_dir/<SEQ>/gt/gt.txt + seqinfo.ini. Devuelve {seq: n_frames}."""
    seq_lengths = {}
    for seq in seqs:
        info = read_seqinfo(SEQ_ROOT / seq)
        frames = half_val_frames(info["seq_length"])
        gt = read_mot_file(SEQ_ROOT / seq / "gt" / "gt.txt")
        gt = gt[(gt[:, 0] >= frames[0]) & (gt[:, 0] <= frames[-1])].copy()
        gt[:, 0] -= frames[0] - 1

        out = Path(gt_dir) / seq
        (out / "gt").mkdir(parents=True, exist_ok=True)
        np.savetxt(out / "gt" / "gt.txt", gt, delimiter=",",
                   fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.5f"])
        (out / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={info['frame_rate']}\n"
            f"seqLength={len(frames)}\nimWidth={info['width']}\nimHeight={info['height']}\n"
            f"imExt={info['img_ext']}\n")
        seq_lengths[seq] = len(frames)
    return seq_lengths


def evaluate_half_val(results_dir, trackers, seqs):
    """Evalúa <results_dir>/<tracker>/data/<SEQ>.txt. Devuelve {tracker: {seq|'COMBINED_SEQ': métricas}}."""
    trackeval = _import_trackeval()
    results_dir = Path(results_dir)
    work = results_dir / "_trackeval"
    seq_lengths = prepare_half_val_gt(seqs, work / "gt")

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({"USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
                        "PLOT_CURVES": False, "OUTPUT_DETAILED": False, "OUTPUT_SUMMARY": False,
                        "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True})
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(work / "gt"),
        "TRACKERS_FOLDER": str(results_dir),
        "OUTPUT_FOLDER": str(work / "output"),
        "TRACKERS_TO_EVAL": list(trackers),
        "BENCHMARK": "MOT17",
        "SKIP_SPLIT_FOL": True,     # las carpetas ya apuntan directo a la partición
        "SEQ_INFO": seq_lengths,    # secuencias a evaluar y su largo
        "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    quiet = {"PRINT_CONFIG": False}
    metrics = [trackeval.metrics.HOTA(quiet), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)]
    raw, _ = evaluator.evaluate([dataset], metrics)
    raw = raw["MotChallenge2DBox"]

    return {t: {seq: _summarize(raw[t][seq]["pedestrian"]) for seq in raw[t]} for t in trackers}


def _summarize(r):
    return {
        "MOTA": 100 * r["CLEAR"]["MOTA"],
        "IDF1": 100 * r["Identity"]["IDF1"],
        "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
        "IDs": int(r["CLEAR"]["IDSW"]),
        "FP": int(r["CLEAR"]["CLR_FP"]),
        "FN": int(r["CLEAR"]["CLR_FN"]),
    }


def format_table(results, seqs=None, name_width=26):
    """Tabla de texto con COMBINED_SEQ (y cada secuencia si se pide)."""
    header = f"{'tracker':<{name_width}}{'MOTA':>7}{'IDF1':>7}{'HOTA':>7}{'IDs':>7}{'FP':>8}{'FN':>8}"
    lines = [header, "-" * len(header)]
    for tracker, per_seq in results.items():
        for seq in (seqs or []) + ["COMBINED_SEQ"]:
            m = per_seq[seq]
            name = tracker if seq == "COMBINED_SEQ" else f"  {seq}"
            lines.append(f"{name:<{name_width}}{m['MOTA']:7.1f}{m['IDF1']:7.1f}{m['HOTA']:7.1f}"
                         f"{m['IDs']:7d}{m['FP']:8d}{m['FN']:8d}")
    return "\n".join(lines)


def results_to_rows(results):
    return [{"tracker": t, "seq": s, **{k: round(v, 2) for k, v in m.items()}}
            for t, per_seq in results.items() for s, m in per_seq.items()]
