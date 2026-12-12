"""Verify the full-batch GD iteration count for the theta-zero linear baseline."""

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from A_Main import load_one_angle
from A_Model import split_train_val_test


TARGET_GAP = 0.001
TARGET_RELATIVE_DISTANCES = (0.01, 0.001)
ANGLE_INDEX = 1
SPLIT_SEED = 123
VALIDATION_SIZE = 5000
TEST_SIZE = 5000
BLAS_THREADS = 1


def cpu_name():
    if platform.system() != "Windows":
        return platform.processor() or platform.machine()

    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    return name.strip()


def verify_convergence(design, targets):
    samples = len(design)
    gram = (design.T @ design) / samples
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    alpha, beta = float(eigenvalues[0]), float(eigenvalues[-1])
    eta = 1.0 / beta
    optimum = np.linalg.solve(gram, (design.T @ targets) / samples)
    weights = np.zeros_like(optimum)

    residuals = design @ optimum - targets
    optimum_loss = float(np.vdot(residuals, residuals)) / (2 * samples)

    # With zero initialization, the initial error in each direction is -W*.
    initial_modes = eigenvectors.T @ (-optimum)
    mode_gaps = 0.5 * eigenvalues * np.square(initial_modes).sum(axis=1)
    factors = 1.0 - eta * eigenvalues
    initial_gap = float(mode_gaps.sum())
    rate = 1.0 - alpha / beta
    guaranteed_updates = math.ceil(math.log(TARGET_GAP / initial_gap) / (2.0 * math.log(rate)))
    distance_bounds = [math.ceil(math.log(target) / math.log(rate)) for target in TARGET_RELATIVE_DISTANCES]
    iterations = np.arange(max(guaranteed_updates, *distance_bounds) + 1)
    analytical_gaps = np.power(factors[None, :], 2 * iterations[:, None]) @ mode_gaps
    upper_bounds = initial_gap * rate ** (2 * iterations)
    mode_distances_squared = np.square(initial_modes).sum(axis=1)
    analytical_distances = np.sqrt(np.power(factors[None, :], 2 * iterations[:, None]) @ mode_distances_squared)
    initial_distance = float(np.linalg.norm(optimum))
    distance_upper_bounds = initial_distance * rate ** iterations

    # Warm up the kernels and reuse the residual buffer. The timed loop uses
    # predictions and residuals from every training row for each update.
    np.matmul(design, weights, out=residuals)
    residuals -= targets
    initial_loss = float(np.vdot(residuals, residuals)) / (2 * samples)
    _ = design.T @ residuals
    losses = [initial_loss]
    measured_distances = [initial_distance]
    elapsed_seconds = [0.0]
    elapsed = 0.0
    for _ in iterations[1:]:
        started = perf_counter()
        gradient = design.T @ residuals / samples
        weights -= eta * gradient
        np.matmul(design, weights, out=residuals)
        residuals -= targets
        losses.append(float(np.vdot(residuals, residuals)) / (2 * samples))
        elapsed += perf_counter() - started
        elapsed_seconds.append(elapsed)
        measured_distances.append(float(np.linalg.norm(weights - optimum)))

    measured_gaps = np.array(losses) - optimum_loss
    if not np.allclose(measured_gaps, analytical_gaps, rtol=1e-9, atol=1e-12):
        raise RuntimeError("Direct full-batch updates did not agree with the spectral calculation.")
    if not np.allclose(measured_distances, analytical_distances, rtol=1e-9, atol=1e-12):
        raise RuntimeError("Measured parameter distances did not agree with the spectral calculation.")
    analytical_update = int(np.flatnonzero(analytical_gaps <= TARGET_GAP)[0])
    actual_update = int(np.flatnonzero(measured_gaps <= TARGET_GAP)[0])
    loss_slice = slice(0, guaranteed_updates + 1)
    loss_rows = zip(iterations[loss_slice], losses[loss_slice], measured_gaps[loss_slice],
                    analytical_gaps[loss_slice], upper_bounds[loss_slice], elapsed_seconds[loss_slice])
    relative_distances = np.asarray(measured_distances) / initial_distance
    distance_rows = zip(iterations, measured_distances, analytical_distances,
                        distance_upper_bounds, relative_distances)
    summary = {
        "angle_degrees": 0,
        "samples": samples,
        "validation_samples": VALIDATION_SIZE,
        "test_samples": TEST_SIZE,
        "split_seed": SPLIT_SEED,
        "alpha": alpha,
        "beta": beta,
        "condition_number": beta / alpha,
        "eta": eta,
        "initial_distance": initial_distance,
        "initial_gap": initial_gap,
        "initial_loss": initial_loss,
        "optimum_loss": optimum_loss,
        "target_gap": TARGET_GAP,
        "first_analytical_update": analytical_update,
        "first_actual_update": actual_update,
        "guaranteed_updates": guaranteed_updates,
        "gap_at_previous_update": float(measured_gaps[actual_update - 1]),
        "gap_at_target_update": float(measured_gaps[actual_update]),
        "seconds_to_target": elapsed_seconds[actual_update],
        "cpu": cpu_name(),
        "blas_threads": BLAS_THREADS,
        "blas_backends": [{name: value for name, value in backend.items() if name != "filepath"}
                          for backend in threadpool_info()],
        "timing_scope": "Full-batch gradient updates and post-update losses; excludes setup, warm-up, and file I/O.",
        "parameter_distance_targets": [
            {
                "relative_distance": target,
                "first_analytical_update": int(np.flatnonzero(analytical_distances / initial_distance <= target)[0]),
                "first_actual_update": int(np.flatnonzero(relative_distances <= target)[0]),
                "guaranteed_updates": bound,
            }
            for target, bound in zip(TARGET_RELATIVE_DISTANCES, distance_bounds)
        ],
    }
    return loss_rows, distance_rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for the linear convergence CSV and summary JSON")
    output_dir = parser.parse_args().output_dir.resolve()
    csv_path = output_dir / "linear_convergence.csv"
    distance_path = output_dir / "linear_parameter_convergence.csv"
    json_path = output_dir / "linear_baseline_summary.json"
    if any(path.exists() for path in (csv_path, distance_path, json_path)):
        parser.error(f"linear baseline output already exists in {output_dir}")

    mat_dir = Path(__file__).resolve().parents[1] / "B_Whitening" / "B_OUTFILE"
    flux, current = load_one_angle(mat_dir, "Normal", ANGLE_INDEX)
    train, _, _ = split_train_val_test(len(flux), VALIDATION_SIZE, TEST_SIZE, seed=SPLIT_SEED)
    design = np.column_stack((flux[train].astype(np.float64), np.ones(len(train))))
    targets = current[train].astype(np.float64)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        loss_rows, distance_rows, summary = verify_convergence(design, targets)

    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iteration", "loss", "train_gap", "analytical_gap", "upper_bound_gap", "elapsed_seconds"))
        writer.writerows(loss_rows)
    with distance_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iteration", "measured_weight_distance", "analytical_weight_distance",
                         "upper_bound_weight_distance", "measured_relative_distance"))
        writer.writerows(distance_rows)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(
        f"Target gap {TARGET_GAP:g}: analytical {summary['first_analytical_update']} updates, "
        f"direct full-batch GD {summary['first_actual_update']} updates "
        f"in {summary['seconds_to_target']:.3f} s, "
        f"guarantee {summary['guaranteed_updates']} updates."
    )
    print(f"Wrote {csv_path}, {distance_path}, and {json_path}")


if __name__ == "__main__":
    main()
