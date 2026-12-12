import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import torch

from A_Main import load_one_angle
from A_Model import Find_iLUT_NN_Model


class Trial(NamedTuple):
    lr: float
    weight_decay: float = 0.0
    momentum: float = 0.0
    sam_rho: float | None = None


GRIDS = {
    "SGD": ("sgd", [Trial(lr, momentum=0.9) for lr in (0.01, 0.03, 0.1)]),
    "Adam": ("adam", [Trial(lr) for lr in (0.0002, 0.0005, 0.001)]),
    "AdamW": ("adamw", [Trial(lr, weight_decay=0.01) for lr in (0.0002, 0.0005, 0.001)]),
    "SAM (Adam)": (
        "sam",
        [Trial(0.0005, sam_rho=0.005), Trial(0.0005, sam_rho=0.05), Trial(0.001, sam_rho=0.005)],
    ),
}
PILOT_SEED = 2026
BENCHMARK_SEEDS = (123, 456, 789)
K_LIST = (0,)
FIELDS = [
    "optimizer", "trial", "seed", "lr", "weight_decay", "momentum", "sam_rho",
    "epochs", "best_epoch", "best_train_mae", "best_val_mae", "test_mae",
    "train_seconds", "loss_csv", "checkpoint",
]


def run_trial(lam, current, output_dir, label, trial_number, seed, epochs, stage):
    optimizer_name, candidates = GRIDS[label]
    options = candidates[trial_number - 1]._asdict()
    sam_rho = options["sam_rho"]
    if sam_rho is None:
        del options["sam_rho"]
    tag = f"{optimizer_name}_{stage}_trial{trial_number}_seed{seed}"
    checkpoint = output_dir / "checkpoints" / f"{tag}_best.pth" if stage == "benchmark" else None
    print(f"\n{stage.upper()} | {label} | trial {trial_number} | seed {seed} | {options}", flush=True)
    torch.manual_seed(seed)
    result = Find_iLUT_NN_Model(
        lam, current, K_LIST[0], "Normal", epochs=epochs, batch_size=2048,
        VAL_N=5000, TEST_N=5000, split_seed=123, use_amp=True,
        scheduler_patience=50, scheduler_factor=0.7, lr_min=1e-6,
        earlystop_train_loss=0.0, stop_on_min_lr_patience=0,
        num_layers=6, num_neurons=768, dropout_rate=0.0,
        optimizer_name=optimizer_name, test_mode="skip" if stage == "pilot" else "at_end",
        run_tag=tag, output_dir=output_dir / "curves", save_ckpt=False, log_every=10,
        best_weights_path=checkpoint,
        **options,
    )
    row = {
        "optimizer": label,
        "trial": trial_number,
        "seed": seed,
        **candidates[trial_number - 1]._asdict(),
        "epochs": result["epochs_ran"],
        "best_epoch": result["best_epoch"],
        "best_train_mae": result["best_train"],
        "best_val_mae": result["best_val"],
        "test_mae": result["best_test"],
        "train_seconds": result["total_time_s"],
        "loss_csv": Path(result["csv_path"]).relative_to(output_dir).as_posix(),
        "checkpoint": checkpoint.relative_to(output_dir).as_posix() if checkpoint is not None else "",
    }
    print(
        f"Best validation MAE {row['best_val_mae']:.6f} at epoch {row['best_epoch']} | "
        f"test MAE {row['test_mae']} | {row['train_seconds']:.2f} s",
        flush=True,
    )
    return row


def main():
    training_dir = Path(__file__).resolve().parent
    root = training_dir / "C4_Optimizer_Comparison"
    parser = argparse.ArgumentParser(description="Compare optimizers on the first Normal angle.")
    parser.add_argument("--pilot-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=root / datetime.now().strftime("theta0_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    if min(args.pilot_epochs, args.epochs) < 1:
        parser.error("epoch counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the FP16 benchmark.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True)
    print(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}; outputs: {output_dir}", flush=True)
    mat_dir = training_dir.parent / "B_Whitening" / "B_OUTFILE"
    lam, current = load_one_angle(mat_dir, "Normal", K_LIST[0] + 1)

    selected = {}
    with (output_dir / "pilot.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for label, (_, candidates) in GRIDS.items():
            rows = []
            for trial_number in range(1, len(candidates) + 1):
                row = run_trial(lam, current, output_dir, label, trial_number, PILOT_SEED, args.pilot_epochs, "pilot")
                rows.append(row)
                writer.writerow(row)
                handle.flush()
            viable = [row for row in rows if row["best_epoch"] is not None]
            if not viable:
                raise RuntimeError(f"{label}: no pilot produced a finite validation MAE.")
            selected[label] = min(viable, key=lambda row: row["best_val_mae"])["trial"]

    print(f"Pilot selections: {selected}", flush=True)
    labels = list(GRIDS)
    with (output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for offset, seed in enumerate(BENCHMARK_SEEDS):
            for label in labels[offset:] + labels[:offset]:
                row = run_trial(lam, current, output_dir, label, selected[label], seed, args.epochs, "benchmark")
                if row["test_mae"] is None:
                    raise RuntimeError(f"{label}, seed {seed}: no model met the validation selection criterion.")
                writer.writerow(row)
                handle.flush()
    print(f"Completed benchmark: {output_dir / 'benchmark.csv'}", flush=True)


if __name__ == "__main__":
    main()
