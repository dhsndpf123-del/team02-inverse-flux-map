"""Summarize and plot the repeated single-angle optimizer benchmark."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator


OPTIMIZERS = {
    "sgd": ("SGD", "#2761A4", "-"),
    "adam": ("Adam", "#008078", "--"),
    "adamw": ("AdamW", "#B45124", "-."),
    "sam": ("SAM (Adam)", "#8053A0", ":"),
}
VALIDATION_TARGETS = (0.03, 0.02, 0.01)
TRIAL_SETTINGS = ("lr", "momentum", "weight_decay", "sam_rho")


def read_results(result_dir):
    records = {name: {} for name in OPTIMIZERS}
    with (result_dir / "benchmark.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            name = row["optimizer"].strip().lower()
            if name == "sam (adam)":
                name = "sam"
            if name not in records:
                raise ValueError(f"Unknown optimizer {name!r} in benchmark.csv")
            seed = row["seed"]
            if seed in records[name]:
                raise ValueError(f"Duplicate benchmark result for {name}, seed {seed}")
            records[name][seed] = row

    for name, by_seed in records.items():
        if not by_seed:
            raise ValueError(f"No benchmark results for {name}")
    return records


def read_history(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = np.asarray([
            (int(row["epoch"]), float(row["time_s"]), float(row["val_loss"]))
            for row in csv.DictReader(handle)
        ])
    if not rows.size or not np.isfinite(rows).all():
        raise ValueError(f"Missing or non-finite history in {path}")

    epoch, seconds, validation = rows.T
    if np.any(np.diff(epoch) <= 0) or np.any(seconds <= 0) or np.any(validation <= 0):
        raise ValueError(f"Invalid epoch, duration, or validation MAE in {path}")
    return epoch, seconds.cumsum(), np.minimum.accumulate(validation)


def summarize_trials(records, histories):
    # End of the shortest completed run, measured from the epoch timing logs.
    time_budget = min(elapsed[-1] for runs in histories.values() for _, elapsed, _ in runs)
    summary = []
    for name, by_seed in records.items():
        trials = list(by_seed.values())
        settings = {tuple(trial[key] for key in TRIAL_SETTINGS) for trial in trials}
        if len(settings) != 1:
            raise ValueError(f"Final settings differ across {name} seeds")

        times = np.array([float(trial["train_seconds"]) for trial in trials])
        epochs_ran = np.array([int(trial["epochs"]) for trial in trials])
        runs = histories[name]
        values_at_budget = []
        for _, elapsed, validation in runs:
            index = np.searchsorted(elapsed, time_budget, side="right") - 1
            if index >= 0:
                values_at_budget.append(validation[index])

        row = {
            "optimizer": OPTIMIZERS[name][0],
            "seed_count": len(by_seed),
            "seeds": ",".join(by_seed),
            **dict(zip(TRIAL_SETTINGS, next(iter(settings)))),
        }
        for metric in ("best_val_mae", "test_mae"):
            values = np.array([float(trial[metric]) for trial in trials])
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {metric} values for {name}")
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_sample_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""

        row.update({
            "train_seconds_median": np.median(times),
            "seconds_per_epoch_median": np.median(times / epochs_ran),
            "equal_time_budget_s": time_budget,
            "best_val_mae_at_equal_time_median": (
                np.median(values_at_budget) if len(values_at_budget) == len(runs) else ""
            ),
        })
        for target in VALIDATION_TARGETS:
            first_epochs = []
            first_times = []
            for epochs, elapsed, validation in runs:
                reached = np.flatnonzero(validation <= target)
                if reached.size:
                    first_epochs.append(epochs[reached[0]])
                    first_times.append(elapsed[reached[0]])
            prefix = f"val_le_{target:g}".replace(".", "p")
            row[f"{prefix}_reached"] = len(first_epochs)
            row[f"{prefix}_first_epoch_median"] = np.median(first_epochs) if first_epochs else ""
            row[f"{prefix}_first_seconds_median"] = np.median(first_times) if first_times else ""
        summary.append(row)
    return summary


def median_curve(histories, x_index):
    # Use only the range observed by every seed. An epoch's validation result
    # first becomes available at the end of that epoch.
    start = max(history[x_index][0] for history in histories)
    end = min(history[x_index][-1] for history in histories)
    if start > end:
        raise ValueError("Benchmark histories have no common range across seeds")
    points = np.unique(np.concatenate([
        history[x_index][(history[x_index] >= start) & (history[x_index] <= end)]
        for history in histories
    ]))
    values = []
    for history in histories:
        indices = np.searchsorted(history[x_index], points, side="right") - 1
        values.append(history[2][indices])
    return points, np.median(values, axis=0)


def plot_convergence(axes, histories):
    for name, runs in histories.items():
        label, color, line_style = OPTIMIZERS[name]
        for x_index, axis in enumerate(axes):
            x, y = median_curve(runs, x_index)
            axis.step(x, y, where="post", label=label, color=color, linestyle=line_style, linewidth=2.2)

    target = VALIDATION_TARGETS[-1]
    for axis, xlabel, title in zip(
        axes, ("Epoch", "Cumulative training time (s)"), ("Convergence by epoch", "Convergence by time")
    ):
        axis.axhline(target, color="#737783", linestyle=(0, (2, 3)), linewidth=0.95)
        axis.annotate(f"MAE {target:g}", (0.98, target), xycoords=("axes fraction", "data"),
                      xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color="#565C69")
        axis.set(xlabel=xlabel, ylabel="Whitened validation MAE", yscale="log", title=title)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5, 7)))
        axis.yaxis.set_minor_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_xlim(left=0)
        axis.grid(axis="y", which="both", alpha=0.22)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_run_summary(axis, records, column, title, xlabel, precision):
    max_value = 0.0
    for position, (name, by_seed) in enumerate(records.items()):
        _, color, _ = OPTIMIZERS[name]
        values = np.array([float(row[column]) for row in by_seed.values()])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Invalid {column} values for {name}")
        median = np.median(values)
        last = max(values)
        max_value = max(max_value, last)
        axis.barh(position, median, height=0.50, color=color, alpha=0.20)
        offsets = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0]
        axis.scatter(values, position + np.asarray(offsets), s=31, color=color,
                     edgecolor="white", linewidth=0.6, zorder=3)
        axis.annotate(f"{median:.{precision}f}", (last, position), xytext=(7, 0),
                      textcoords="offset points", ha="left", va="center", color="#20242D")

    axis.set_yticks(range(len(OPTIMIZERS)), [style[0] for style in OPTIMIZERS.values()])
    axis.invert_yaxis()
    axis.set(xlim=(0, max_value * 1.2), title=title, xlabel=xlabel)
    axis.grid(axis="x", alpha=0.26)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="Directory containing benchmark.csv and the referenced loss CSVs")
    result_dir = parser.parse_args().result_dir
    records = read_results(result_dir)
    histories = {
        name: [read_history(result_dir / row["loss_csv"]) for row in by_seed.values()]
        for name, by_seed in records.items()
    }
    summary = summarize_trials(records, histories)
    summary_csv = result_dir / "optimizer_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(summary_csv.resolve())

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelcolor": "#20242D",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "text.color": "#20242D",
        "xtick.color": "#424956",
        "ytick.color": "#424956",
    })
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), gridspec_kw={"height_ratios": (1.25, 1)})
    plot_convergence(axes[0], histories)
    plot_run_summary(axes[1, 0], records, "test_mae", "Held-out test error", "Whitened test MAE", 5)
    plot_run_summary(axes[1, 1], records, "train_seconds", "Training cost", "Total training time (s)", 1)

    figure.suptitle("Optimizer comparison at θ = 0°", fontsize=17, weight="bold", y=0.98)
    figure.text(0.5, 0.937, "Curves show median best-so-far validation MAE. Bars show medians and dots show individual runs.",
                ha="center", color="#424956", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.921), ncol=4, frameon=False)
    figure.subplots_adjust(left=0.115, right=0.96, top=0.84, bottom=0.09, wspace=0.36, hspace=0.43)
    output = result_dir / "optimizer_comparison.png"
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(output.resolve())


if __name__ == "__main__":
    main()
