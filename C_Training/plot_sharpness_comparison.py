"""Plot common-radius sharpness and measured MLP convergence for a report."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
import numpy as np

from plot_optimizer_comparison import OPTIMIZERS, median_curve, read_history, read_results


def read_sharpness(path, records):
    groups = {name: {} for name in OPTIMIZERS}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            name = row["optimizer"].strip().lower()
            if name == "sam (adam)":
                name = "sam"
            seed = row["seed"]
            if name not in groups or seed not in records[name]:
                raise ValueError(f"Unexpected optimizer or seed in {path}: {name}, {seed}")
            radius = float(row["radius"])
            values = np.array([float(row[key]) for key in ("base_mae", "worst_mae", "delta_mae")])
            if not np.isfinite(radius) or radius <= 0 or not np.isfinite(values).all():
                raise ValueError(f"Invalid sharpness row in {path}: {name}, seed {seed}")
            if values[0] < 0 or values[2] < 0 or not np.isclose(values[1] - values[0], values[2]):
                raise ValueError(f"Inconsistent MAE values in {path}: {name}, seed {seed}")
            at_radius = groups[name].setdefault(radius, {})
            if seed in at_radius:
                raise ValueError(f"Duplicate sharpness result in {path}: {name}, seed {seed}, radius {radius:g}")
            at_radius[seed] = values

    radii = sorted(groups[next(iter(groups))])
    if not radii:
        raise ValueError(f"No sharpness results in {path}")
    for name, by_radius in groups.items():
        if sorted(by_radius) != radii or any(set(rows) != set(records[name]) for rows in by_radius.values()):
            raise ValueError(f"Incomplete common-radius results for {name} in {path}")

    samples = {
        name: np.array([[by_radius[radius][seed] for seed in records[name]] for radius in radii])
        for name, by_radius in groups.items()
    }
    return np.array(radii), samples


def plot_sharpness(result_dir, radii, samples, primary_radius):
    primary = np.flatnonzero(np.isclose(radii, primary_radius, rtol=0, atol=1e-12))
    if not primary.size:
        raise ValueError(f"Primary radius {primary_radius:g} is absent from sharpness_runs.csv")

    figure, (sweep, comparison) = plt.subplots(1, 2, figsize=(6.7, 3.35))
    for position, (name, (label, color, line)) in enumerate(OPTIMIZERS.items()):
        deltas = samples[name][:, :, 2] * 1000
        spread = deltas.std(axis=1, ddof=1) if deltas.shape[1] > 1 else None
        sweep.errorbar(radii, deltas.mean(axis=1), yerr=spread, marker="o", markersize=4,
                       linestyle=line, color=color, capsize=2.5, linewidth=1.6, label=label)

        clean, worst = samples[name][primary[0], :, :2].mean(axis=0)
        comparison.hlines(position, clean, worst, color=color, linewidth=2.2)
        comparison.plot(clean, position, "o", color=color, markerfacecolor="white",
                        markeredgewidth=1.4, markersize=5, zorder=3)
        comparison.plot(worst, position, "o", color=color, markersize=5, zorder=3)

    sweep.axvline(primary_radius, color="#A5ADB5", linestyle=":", linewidth=1.0, zorder=0)
    sweep.set_xticks(radii, [f"{radius:g}" for radius in radii])
    sweep.set(xlabel="Common evaluation radius (ρ)", ylabel="ΔMAE (×10⁻³)",
              title="Mean ΔMAE ± sample SD", ylim=(0, None))
    sweep.grid(axis="y", alpha=0.23)

    comparison.set_yticks(range(len(OPTIMIZERS)), [style[0] for style in OPTIMIZERS.values()])
    comparison.set(xlabel="Validation MAE", title=f"Mean MAE at ρ = {primary_radius:g}")
    comparison.invert_yaxis()
    comparison.xaxis.set_major_locator(MaxNLocator(nbins=4))
    comparison.grid(axis="x", alpha=0.23)
    comparison.legend(handles=[
        Line2D([], [], color="#364454", marker="o", markersize=4, markerfacecolor="white",
               linestyle="none", label="Clean"),
        Line2D([], [], color="#364454", marker="o", markersize=4,
               linestyle="none", label="Worst found"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False,
        fontsize=8.5, handletextpad=0.3, columnspacing=0.8)

    handles, labels = sweep.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4,
                  frameon=False, handlelength=2.2, columnspacing=1.2)
    figure.subplots_adjust(left=0.10, right=0.978, top=0.79, bottom=0.29, wspace=0.47)
    save_figure(figure, result_dir / "sharpness_comparison.png")


def plot_compact_convergence(result_dir, records):
    figure, axis = plt.subplots(figsize=(6.7, 2.9))
    for name, (label, color, line) in OPTIMIZERS.items():
        histories = [read_history(result_dir / row["loss_csv"]) for row in records[name].values()]
        seconds, validation = median_curve(histories, x_index=1)
        axis.step(seconds, validation, where="post", linewidth=2, label=label,
                  color=color, linestyle=line)

    target = 0.02
    axis.axhline(target, color="#697685", linestyle=(0, (2, 3)), linewidth=1)
    axis.annotate("MAE 0.02 target", (0.985, target), xycoords=("axes fraction", "data"),
                  xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                  color="#526171", fontsize=8.8)
    axis.set(xlim=(0, None), xlabel="Cumulative training time (s)",
             ylabel="Best validation MAE", yscale="log")
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.grid(axis="y", linewidth=0.6, alpha=0.23)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.225), ncol=4, frameon=False,
                handlelength=2.3, columnspacing=1.25)
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.2, top=0.80)
    save_figure(figure, result_dir / "mlp_convergence_compact.png")


def save_figure(figure, path):
    figure.savefig(path, dpi=270, facecolor="white")
    plt.close(figure)
    print(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="Directory containing the benchmark and sharpness CSVs")
    parser.add_argument("--primary-radius", type=float, default=0.005,
                        help="Common evaluation radius for the before-and-after chart")
    args = parser.parse_args()

    records = read_results(args.result_dir)
    radii, samples = read_sharpness(args.result_dir / "sharpness_runs.csv", records)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelcolor": "#20242D",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "text.color": "#20242D",
        "xtick.color": "#424956",
        "ytick.color": "#424956",
    })
    plot_sharpness(args.result_dir, radii, samples, args.primary_radius)
    plot_compact_convergence(args.result_dir, records)


if __name__ == "__main__":
    main()
