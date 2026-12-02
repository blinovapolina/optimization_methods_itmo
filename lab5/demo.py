"""Сравнение трёх методов, таблица измерений и четыре рисунка"""
import platform
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

from functions import BOUNDS, REFERENCE_F, REFERENCE_X, SUCCESS_THRESHOLD, holder
from run import METHODS, parse_args, trial, write_csv

COLORS = {"hybrid": "#234db5", "ga": "#a64812", "pl": "#14715f"}
PLOT_FLOOR = 1e-14


def save(fig, target):
    fig.savefig(target, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def landscape(img, examples, seed):
    grid = np.linspace(*BOUNDS[0], 350)
    x1, x2 = np.meshgrid(grid, grid)
    z = holder((x1, x2))
    minima = REFERENCE_X * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

    fig, axis = plt.subplots(figsize=(8, 5.2), subplot_kw={"projection": "3d"})
    surface = axis.plot_surface(x1, x2, z, cmap="viridis_r", rcount=130, ccount=130,
                                linewidth=0, antialiased=True, alpha=0.93)
    axis.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="$f(x)$",
             title="Поверхность функции Hölder table")
    axis.view_init(elev=31, azim=-59)
    fig.colorbar(surface, ax=axis, shrink=0.63, pad=0.11, label="$f(x)$")
    save(fig, img / "surface.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.3, 5), layout="constrained",
                             sharex=True, sharey=True)
    relief = LinearSegmentedColormap.from_list("relief", ["#8495ae", "#f2f5fa"])
    for axis, (method, result) in zip(axes, examples.items()):
        fill = axis.contourf(x1, x2, z, levels=np.linspace(-20, 0, 21), cmap=relief)
        axis.scatter(*minima.T, marker="*", s=105, color="#f0be4f",
                     edgecolor="#624818", linewidth=0.6, label="Эталонные минимумы", zorder=3)
        trail = np.array([record[1] for record in result["trajectory"]])
        axis.plot(*trail.T, color=COLORS[method], marker="o", markersize=3,
                  linewidth=1.35, label="Строгие улучшения", zorder=4)
        axis.scatter(*trail[0], marker="s", s=32, color="#222222",
                     label="Первая оценка", zorder=5)
        if result["switches"]:
            switch = result["switches"][0]
            transfer = [record[1] for record in result["trajectory"] if record[0] <= switch][-1]
            axis.scatter(*transfer, marker="x", s=90, color="#c02363",
                         label="Передача в PL", zorder=6)
        axis.scatter(*trail[-1], marker="o", facecolors="none", edgecolors=COLORS[method],
                     linewidths=1.55, s=145, label="Найденное решение", zorder=7)
        axis.set(xlabel="$x_1$", title=METHODS[method], xlim=BOUNDS[0], ylim=BOUNDS[1],
                 xticks=[-10, -5, 0, 5, 10], yticks=[-10, -5, 0, 5, 10], aspect="equal")
    axes[0].set_ylabel("$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", bbox_to_anchor=(0, -0.18),
                   ncol=3, frameon=False, fontsize=9)
    fig.colorbar(fill, ax=list(axes), shrink=0.7, label="$f(x)$", pad=0.025)
    fig.suptitle(f"Траектории обновления лучшего решения (seed = {seed})", fontsize=14)
    save(fig, img / "contour.png")


def convergence(img, examples, histories, seed):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.65), sharey=True, layout="constrained")
    for method, result in examples.items():
        errors = np.maximum(np.abs(result["history"] - REFERENCE_F), PLOT_FLOOR)
        axes[0].step(np.arange(1, len(errors) + 1), errors, where="post",
                     label=METHODS[method], color=COLORS[method], linewidth=1.5)
        max_length = max(len(history) for history in histories[method])
        aligned = [np.pad(history, (0, max_length - len(history)), mode="edge")
                   for history in histories[method]]
        errors = np.maximum(np.abs(np.stack(aligned) - REFERENCE_F), PLOT_FLOOR)
        q1, median, q3 = np.percentile(errors, [25, 50, 75], axis=0)
        nfe = np.arange(1, len(median) + 1)
        axes[1].plot(nfe, median, color=COLORS[method], linewidth=1.6)
        axes[1].fill_between(nfe, q1, q3, color=COLORS[method], alpha=0.15)
    for axis in axes:
        for index, switch in enumerate(examples["hybrid"]["switches"]):
            axis.axvline(switch, color="#565e73", linestyle="--", linewidth=1.1,
                         label=f"ГА → PL ({switch} NFE)" if index == 0 else None)
        axis.axhline(SUCCESS_THRESHOLD, color="#7c6d81", linestyle=":",
                     linewidth=1.1, label="Порог успеха")
        axis.set(xlabel="Вызовы целевой функции (NFE)", yscale="log")
        axis.grid(alpha=0.21, which="major")
    axes[0].set(title=f"Отдельный запуск (seed = {seed})", ylabel="Абсолютная ошибка")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].set_title(f"Медиана и интервал Q1–Q3 ({len(histories['hybrid'])} запусков)")
    save(fig, img / "convergence.png")


def boxplot(img, rows):
    fig, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    values = [[max(row["error"], PLOT_FLOOR) for row in rows if row["method"] == method]
              for method in METHODS]
    boxes = axis.boxplot(values, tick_labels=list(METHODS.values()), patch_artist=True,
                         widths=0.48, medianprops={"color": "#111827", "linewidth": 1.7})
    for box, color in zip(boxes["boxes"], COLORS.values()):
        box.set_facecolor(color)
        box.set_alpha(0.55)
    axis.axhline(SUCCESS_THRESHOLD, linestyle=":", color="#7c6d81", label="Порог успеха")
    axis.set(yscale="log", ylabel="Абсолютная ошибка",
             title=f"Распределение конечной ошибки ({len(values[0])} запусков на метод)")
    axis.grid(axis="y", alpha=0.21)
    axis.legend(loc="upper right")
    save(fig, img / "boxplot.png")


def environment():
    processor = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        description = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                     capture_output=True, text=True, check=False)
        processor = description.stdout.strip() or processor
        operating_system = f"macOS {platform.mac_ver()[0]}"
    else:
        operating_system = platform.platform()
    return f"{processor}; {operating_system}; Python {platform.python_version()}"


def main():
    args = parse_args(__doc__, comparison=True)
    img = args.output / "img"
    img.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = {method: [] for method in METHODS}
    examples = {}
    for seed in range(args.seed, args.seed + args.runs):
        # Циклический порядок снижает влияние очередности на замеры времени.
        methods = list(METHODS)
        offset = (seed - args.seed) % len(methods)
        for method in methods[offset:] + methods[:offset]:
            row, result = trial(method, seed, args.max_nfe)
            history = result["history"]
            hits = np.flatnonzero(np.abs(history - REFERENCE_F) <= SUCCESS_THRESHOLD)
            row["first_success_nfe"] = int(hits[0] + 1) if hits.size else ""
            row["f_at_switch"] = (float(history[result["switches"][0] - 1])
                                  if result["switches"] else "")
            rows.append(row)
            histories[method].append(history)
            if seed == args.seed:
                examples[method] = result
    rows.sort(key=lambda row: (list(METHODS).index(row["method"]), row["seed"]))
    examples = {method: examples[method] for method in METHODS}
    write_csv(rows, args.output / "results.csv")
    landscape(img, examples, args.seed)
    convergence(img, examples, histories, args.seed)
    boxplot(img, rows)
    print(environment())
    for method, label in METHODS.items():
        group = [row for row in rows if row["method"] == method]
        success = [row["first_success_nfe"] for row in group if row["success"]]
        errors = [row["error"] for row in group]
        print(f"{label}: успех {len(success)}/{len(group)}, "
              f"медиана ошибки {np.median(errors):.6g}, "
              f"медиана NFE до порога {np.median(success) if success else '—'}, "
              f"среднее время {np.mean([row['seconds'] for row in group]):.5f} с")


if __name__ == "__main__":
    main()
