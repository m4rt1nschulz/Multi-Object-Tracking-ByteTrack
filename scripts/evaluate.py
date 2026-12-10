"""Evalúa resultados de tracking en MOT17 half-val con TrackEval (MOTA, IDF1, HOTA, IDs).

Uso (desde la raíz del repo):
    uv run python scripts/run_tracker.py --seqs all --tracker sort --source yolox_ablation --split val_half --out results/sort
    uv run python scripts/run_tracker.py --seqs all --tracker byte --source yolox_ablation --split val_half --out results/byte
    uv run python scripts/evaluate.py --results results --trackers sort byte

TrackEval espera: <results>/<tracker>/data/<SEQ>.txt. El GT de half-val se genera solo
(frames N//2+2 .. N renumerados desde 1, como el repo oficial). Ver src/evaluation.py.
"""

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import evaluate_half_val, format_table, results_to_rows  # noqa: E402
from src.pipeline import ALL_SEQS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="carpeta con <tracker>/data/<SEQ>.txt")
    parser.add_argument("--trackers", nargs="+", required=True)
    parser.add_argument("--seqs", nargs="+", default=ALL_SEQS)
    parser.add_argument("--per-seq", action="store_true", help="mostrar también cada secuencia")
    args = parser.parse_args()

    results = evaluate_half_val(args.results, args.trackers, args.seqs)
    print("\nMOT17 half-val (" + ", ".join(args.seqs) + ")")
    print(format_table(results, args.seqs if args.per_seq else None))

    csv_path = Path(args.results) / "metricas.csv"
    rows = results_to_rows(results)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nTabla guardada en {csv_path}")


if __name__ == "__main__":
    main()
