"""Measure a common-radius approximation to worst-case validation MAE increase.

Every checkpoint uses the same held-out rows, full FP32, and the same L2
projected gradient ascent schedule. The zero perturbation is always a candidate,
so the reported increase is nonnegative. The maximum over the searched points
is an estimate of the neighborhood maximum.
"""

import argparse
import csv
import math
import statistics
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.func import functional_call
from torch.nn.utils import parameters_to_vector

from A_Main import load_one_angle
from A_Model import Create_Model, split_train_val_test


RADII = (0.001, 0.005, 0.01)
SEARCH_STEPS = 10
SEARCH_SEED = 20261124
STEP_SCALE = 0.25
RANDOM_STARTS = 2
N_VALIDATION = 5000
N_TEST = 5000
SPLIT_SEED = 123
METRICS = ("base_mae", "worst_mae", "delta_mae")


def start_directions(size, device, seed):
    generator = torch.Generator().manual_seed(seed)
    zeros = torch.zeros(size, dtype=torch.float32, device=device)
    starts = [zeros]
    for _ in range(RANDOM_STARTS):
        direction = torch.randn(size, generator=generator, dtype=torch.float32)
        starts.append((direction / direction.norm()).to(device))
    return starts


def flat_model_loss(model, inputs, targets):
    params = dict(model.named_parameters())
    sizes = [param.numel() for param in params.values()]
    center = parameters_to_vector(param.detach() for param in params.values())

    def loss(delta):
        displaced = (center + delta).split(sizes)
        weights = {name: value.view_as(param) for (name, param), value in zip(params.items(), displaced)}
        return (functional_call(model, weights, (inputs,)) - targets).abs().mean()

    return center, loss


def search_ball(loss, base_mae, directions, radius, steps):
    """Evaluate each start and all projected updates without changing the model."""
    best_loss = base_mae
    best_norm = base_mae.new_zeros(())
    for direction in directions:
        delta = (radius * direction).requires_grad_()
        for _ in range(steps):
            candidate = loss(delta)
            gradient, = torch.autograd.grad(candidate, delta)
            with torch.no_grad():
                best_norm = torch.where(candidate > best_loss, delta.norm(), best_norm)
                best_loss = torch.maximum(candidate, best_loss)
                delta.add_((gradient / gradient.norm().clamp_min(1e-12)) * (STEP_SCALE * radius))
                delta.mul_((radius / delta.norm().clamp_min(1e-12)).clamp(max=1.0))
        with torch.no_grad():
            candidate = loss(delta)
            best_norm = torch.where(candidate > best_loss, delta.norm(), best_norm)
            best_loss = torch.maximum(candidate, best_loss)
    worst, norm = torch.stack((best_loss, best_norm)).tolist()
    if not math.isfinite(worst) or not math.isfinite(norm) or norm > radius * (1 + 1e-5):
        raise RuntimeError(f"Invalid sharpness search result at radius {radius}: MAE {worst}, norm {norm}")
    return worst, norm


def load_checkpoint(result_dir, run, device):
    checkpoint = (result_dir / run["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(result_dir) or not checkpoint.is_file():
        raise FileNotFoundError(f"Invalid checkpoint path: {checkpoint}")
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Create_Model(**stored.get("model_config", {}))
    if "epoch" in stored and stored["epoch"] != int(run["best_epoch"]):
        raise ValueError(f"Checkpoint epoch does not match benchmark.csv: {checkpoint}")
    model.load_state_dict(stored.get("model", stored))
    return model.eval().to(device=device, dtype=torch.float32).requires_grad_(False)


def evaluate_runs(result_dir, runs, inputs, targets, radii, steps, search_seed):
    records = []
    directions = None
    for run in runs:
        model = load_checkpoint(result_dir, run, inputs.device)
        center, loss = flat_model_loss(model, inputs, targets)
        if directions is None:
            directions = start_directions(center.numel(), inputs.device, search_seed)
        if center.shape != directions[0].shape:
            raise ValueError("All runs must use the same parameter dimensions.")
        with torch.no_grad():
            base_loss = loss(directions[0])
        base = base_loss.item()
        if not math.isclose(base, float(run["best_val_mae"]), rel_tol=1e-4, abs_tol=1e-6):
            raise ValueError(f"Reloaded validation MAE {base:.8g} differs from benchmark.csv for {run['checkpoint']}")
        print(f"{run['optimizer']} | seed {run['seed']} | validation MAE {base:.8f}", flush=True)
        for radius in radii:
            worst, norm = search_ball(loss, base_loss, directions, radius, steps)
            record = {
                **{key: run[key] for key in ("optimizer", "trial", "seed", "best_epoch", "checkpoint")},
                "radius": radius,
                "base_mae": base,
                "worst_mae": worst,
                "delta_mae": worst - base,
                "best_delta_norm": norm,
                "n_validation": inputs.shape[0],
                "search_steps": steps,
                "search_restarts": len(directions),
                "search_seed": search_seed,
                "step_scale": STEP_SCALE,
                "device": str(inputs.device),
            }
            records.append(record)
            print(f"  rho {radius:g} | worst found {worst:.8f} | delta {record['delta_mae']:.8f}", flush=True)
    return records


def summarize(records):
    key = lambda row: (row["optimizer"], row["radius"])
    summary = []
    for (optimizer, radius), rows in groupby(sorted(records, key=key), key=key):
        rows = list(rows)
        result = {"optimizer": optimizer, "radius": radius, "n_seeds": len(rows)}
        for metric in METRICS:
            values = [row[metric] for row in rows]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sample_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(result)
    return summary


def write_csv(path, rows):
    with NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="Run directory containing benchmark.csv and model checkpoints")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--radii", nargs="+", type=float, default=RADII)
    parser.add_argument("--steps", type=int, default=SEARCH_STEPS)
    parser.add_argument("--search-seed", type=int, default=SEARCH_SEED)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if len(set(args.radii)) != len(args.radii) or not all(math.isfinite(r) and r > 0 for r in args.radii):
        parser.error("--radii must contain unique positive finite values")

    result_dir = args.result_dir.resolve()
    with (result_dir / "benchmark.csv").open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    if not runs or not all(run.get("checkpoint") for run in runs):
        parser.error("benchmark.csv must list at least one run and a checkpoint for each row")
    if len({(run["optimizer"], run["seed"]) for run in runs}) != len(runs):
        parser.error("benchmark.csv contains duplicate optimizer and seed pairs")

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    mat_dir = Path(__file__).resolve().parents[1] / "B_Whitening" / "B_OUTFILE"
    flux, current = load_one_angle(mat_dir, "Normal", 1)
    _, val_index, _ = split_train_val_test(len(flux), N_VALIDATION, N_TEST, seed=SPLIT_SEED)
    inputs = torch.from_numpy(flux[val_index]).to(device=device, dtype=torch.float32)
    targets = torch.from_numpy(current[val_index]).to(device=device, dtype=torch.float32)
    records = evaluate_runs(result_dir, runs, inputs, targets, args.radii, args.steps, args.search_seed)
    write_csv(result_dir / "sharpness_runs.csv", records)
    write_csv(result_dir / "sharpness_summary.csv", summarize(records))
    print(f"Completed sharpness evaluation: {result_dir / 'sharpness_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
