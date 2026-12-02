"""Запуск одного метода или серии с выводом CSV"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from functions import BOUNDS, REFERENCE_F, SUCCESS_THRESHOLD, holder
from optimizer import optimize

METHODS = {"hybrid": "Гибрид", "ga": "ГА", "pl": "Метод ломаных"}


def trial(method, seed, max_nfe):
    start = perf_counter()
    result = optimize(holder, BOUNDS, max_nfe=max_nfe, seed=seed, method=method)
    seconds = perf_counter() - start
    x1, x2 = result["x"]
    error = abs(result["f"] - REFERENCE_F)
    row = dict(method=method, seed=seed, x1=float(x1), x2=float(x2), f=result["f"],
               error=error, seconds=seconds, nfe=result["nfe"],
               success=error <= SUCCESS_THRESHOLD)
    return row, result


def write_csv(rows, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args(description, comparison=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--func", choices=["holder"], default="holder")
    parser.add_argument("--seed", type=int, default=1, help="Первый seed серии")
    parser.add_argument("--runs", type=int, default=30 if comparison else 1)
    parser.add_argument("--max-nfe", type=int, default=10000)
    if comparison:
        parser.add_argument("--output", type=Path, default=Path("."))
    else:
        parser.add_argument("--method", choices=METHODS, default="hybrid")
        parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.runs < 1 or not 1 <= args.max_nfe <= 10000:
        parser.error("Требуются seed ≥ 0, runs ≥ 1 и 1 ≤ max-nfe ≤ 10000")
    return args


def main():
    args = parse_args(__doc__)
    rows = []
    for seed in range(args.seed, args.seed + args.runs):
        row, _ = trial(args.method, seed, args.max_nfe)
        rows.append(row)
        print(f"{row['method']} seed={seed}: x*=({row['x1']:.10f}, {row['x2']:.10f}), "
              f"f={row['f']:.12f}, ошибка={row['error']:.6g}, "
              f"NFE={row['nfe']}, время={row['seconds']:.6f} с")
    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()
