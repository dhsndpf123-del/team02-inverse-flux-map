"""Export theta=0 inverse-flux validation data for Validate_Theta0_Optimizers.m."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat, savemat
import torch

from A_Inference import load_best_full_ckpt, predict_white_currents


INFERENCE_DIR = Path(__file__).resolve().parent
ROOT = INFERENCE_DIR.parent
TRAINING = ROOT / "C_Training"
sys.path.insert(0, str(TRAINING))
from A_Model import split_train_val_test


RUN_DIR = TRAINING / "C4_Optimizer_Comparison" / "2026-11-24_theta0_sharpness"
WHITE_FILE = ROOT / "B_Whitening" / "B_OUTFILE" / "Data_HD_ML_White_Normal_COMBINE_1.mat"
FEA_FILE = ROOT / "A_FEA_Dataprocess" / "A1_DenseFEA_MATFILE" / "A5_DenseFEA_ITP55_1_11.mat"
OUTPUT_DIR = INFERENCE_DIR / "D2_Theta0_Validation"
OPTIMIZERS = ("SGD", "Adam", "AdamW", "SAM (Adam)")
SPLIT_SEED = 123
CURRENT_BASE_A = np.array([8.3 * np.sqrt(2), 8.3 * np.sqrt(2), 1000.0, 1000.0])


def inverse_flux_preprocess(white_flux, metadata):
    """Reverse the four flux whitening and min-max scaling operations."""
    offset, scale = metadata.PostW[:4].T
    flux_standardized = np.linalg.solve(metadata.W_Lam[:4, :4], (white_flux * scale + offset).T).T
    return flux_standardized * metadata.Std_Lam[:4] + metadata.Mean_Lam[:4]


def restore_current(white_current, metadata):
    # W_I is the inverse whitening matrix in the saved MotData.
    return (white_current @ metadata.W_I.astype(np.float64).T) * metadata.Std_I + metadata.Mean_I


def forward_fea_flux(current):
    """Interpolate the original fixed-angle four-dimensional FEA forward map."""
    with h5py.File(FEA_FILE, "r") as mat:
        data = mat["MotData"]
        axes = [np.asarray(data[f"I{channel}_In1"]).ravel() for channel in ("dss", "qss", "drs", "qrs")]
        # Read the smallest rectangular subset containing all needed points and neighbors.
        windows = []
        for axis, wave in zip(axes, current.T):
            if wave.min() < axis[0] or wave.max() > axis[-1]:
                raise ValueError("Validation current waveform exceeds the FEA current axes")
            start = max(0, np.searchsorted(axis, wave.min(), side="right") - 1)
            stop = min(len(axis), np.searchsorted(axis, wave.max(), side="right") + 1)
            windows.append(slice(start, stop))
        grid = tuple(axis[window] for axis, window in zip(axes, windows))
        channels = []
        for channel in ("dss", "qss", "drs", "qrs"):
            values = np.asarray(data[f"Lam{channel}_Out1"][tuple(reversed(windows))]).T
            interpolate = RegularGridInterpolator(grid, values, bounds_error=False, fill_value=np.nan)
            channels.append(interpolate(current))
    return np.column_stack(channels)


def make_trajectory(metadata, name, stator_a, rotor_a, phase_deg, duration, view, zoom):
    time = np.arange(round(duration / 1e-4) + 1) * 1e-4
    stator_phase = 2 * np.pi * 10 * time
    rotor_phase = stator_phase + np.deg2rad(phase_deg)
    current = np.column_stack((stator_a * np.cos(stator_phase), stator_a * np.sin(stator_phase),
                               rotor_a * np.cos(rotor_phase), rotor_a * np.sin(rotor_phase)))
    flux = forward_fea_flux(current)
    valid = np.isfinite(flux).all(axis=1)
    if not valid.any():
        raise ValueError(f"No valid points in {name} FEA trajectory")
    flux[~valid] = np.nan

    # Match the dq reflection in E2_Single_Theta_Rated_test before whitening.
    # Applying the same signs again to restored currents unfolds the predictions.
    signs = np.where(flux[:, [2, 3, 2, 3]] < 0.0, -1.0, 1.0)
    standard = (flux * signs - metadata.Mean_Lam[:4]) / metadata.Std_Lam[:4]
    offset, scale = metadata.PostW[:4].T
    white = (standard @ metadata.W_Lam[:4, :4].T - offset) / scale
    fields = {
        "trajectory_description": f"{name} excitation, 10 Hz, {stator_a:g} A / {rotor_a:g} A, "
                                  f"rotor current phase {phase_deg:g} deg",
        "trace_time_s": time,
        "trace_view_s": view,
        "trace_zoom_s": zoom,
        "trace_reference_a": current,
        "trace_flux_wb": flux,
        "trace_fea_valid": valid,
        "trace_error_base_a": [stator_a, stator_a, rotor_a, rotor_a],
    }
    return fields, white, signs


def lut_stencil(query, grid_size):
    """Return the needed vertices and 4-D multilinear weights for in-grid rows."""
    grid = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    valid = (np.abs(query) <= 1.0).all(axis=1)
    points = query[valid]
    lower = (np.searchsorted(grid, points, side="right") - 1).clip(0, grid_size - 2)
    fraction = (points - grid[lower]) / (grid[lower + 1] - grid[lower])
    corners = np.array(list(product((0, 1), repeat=4)))
    nodes = lower[:, None, :] + corners
    unique, index = np.unique(nodes.reshape(-1, 4), axis=0, return_inverse=True)
    weights = np.prod(np.where(corners, fraction[:, None, :], 1 - fraction[:, None, :]), axis=2)
    return valid, grid[unique], index.reshape(-1, len(corners)), weights


def read_runs(run_dir):
    with (run_dir / "benchmark.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    runs = {(row["optimizer"], int(row["seed"])): row for row in rows}
    seeds = sorted({seed for _, seed in runs})
    if not seeds or set(runs) != set(product(OPTIMIZERS, seeds)) or len(rows) != len(runs):
        raise ValueError("benchmark.csv must contain one checkpoint per optimizer and initialization seed")
    return runs, seeds


def save_data(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".mat.tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        savemat(temp_path, fields, appendmat=False, do_compression=True, oned_as="column")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {path}")


def export(run_dir, output_dir, grid_size, device, batch_size):
    run_dir = run_dir.resolve()
    runs, seeds = read_runs(run_dir)
    metadata = loadmat(WHITE_FILE, squeeze_me=True, struct_as_record=False)["MotData"]
    if np.asarray(metadata.Thetar_In1).flat[0] != 0.0:
        raise ValueError("Whitening source must start at theta=0 degrees")
    _, _, test_index = split_train_val_test(len(metadata.Lam_Mat), 5000, 5000, SPLIT_SEED)
    test_white_flux = metadata.Lam_Mat[test_index]
    test_white_current = metadata.I_Mat[test_index]
    test_count = len(test_index)
    paper = make_trajectory(metadata, "Paper", 20, 1600, -160, 0.2, (0.0, 0.2), (0.09, 0.11))
    local = make_trajectory(metadata, "Local project", 8, 800, -170, 0.5, (0.1, 0.3), (0.188, 0.212))
    query = np.concatenate((test_white_flux, paper[1], local[1]))
    signs = np.concatenate((np.ones_like(test_white_flux), paper[2], local[2]))
    direct_valid = np.isfinite(query).all(axis=1)
    lut_valid, vertices, corner_index, weights = lut_stencil(query, grid_size)
    predictions_shape = (len(query), 4, len(seeds), len(OPTIMIZERS))
    predictions = np.full(predictions_shape, np.nan, dtype=np.float32)
    lut_predictions = np.full_like(predictions, np.nan)
    white_mae = np.zeros((len(seeds), len(OPTIMIZERS)))
    best_epoch = np.zeros_like(white_mae, dtype=np.int32)
    print(f"{device}: {direct_valid.sum():,} direct queries, {lut_valid.sum():,} inverse LUT queries, "
          f"{len(vertices):,} distinct LUT vertices for {grid_size} points per axis")

    grid_start = direct_valid.sum()
    model_input = np.concatenate((query[direct_valid], vertices))
    for mode, label in enumerate(OPTIMIZERS):
        for replicate, seed in enumerate(seeds):
            row = runs[label, seed]
            path = (run_dir / row["checkpoint"]).resolve()
            if not path.is_relative_to(run_dir):
                raise ValueError(f"Checkpoint is outside the benchmark directory: {path}")
            epoch = int(row["best_epoch"])
            model = load_best_full_ckpt(path, device, expected_epoch=epoch)
            white = predict_white_currents(model, model_input, device, batch_size)
            measured = np.abs(white[:test_count] - test_white_current).mean(dtype=np.float64)
            expected = float(row["test_mae"])
            if not np.isclose(measured, expected, rtol=1e-4, atol=2e-6):
                raise ValueError(f"Reloaded {label}/{seed} test MAE {measured:.8g} differs from {expected:.8g}")
            white_mae[replicate, mode] = measured
            best_epoch[replicate, mode] = epoch

            predictions[direct_valid, :, replicate, mode] = restore_current(white[:grid_start], metadata) * signs[direct_valid]
            # Evaluate only the 16 neighbors of each query; results equal a full 4-D LUT.
            white_lut = np.einsum("ij,ijk->ik", weights, white[grid_start:][corner_index])
            lut_predictions[lut_valid, :, replicate, mode] = restore_current(white_lut, metadata) * signs[lut_valid]

    common = {
        "theta_deg": 0,
        "optimizer_names": np.array(["SGD", "Adam", "AdamW", "SAM"], dtype=object)[None, :],
        "seeds": seeds,
        "current_base_a": CURRENT_BASE_A,
        "lut_grid_size": grid_size,
        "test_index_matlab": test_index + 1,
        "test_flux_wb": inverse_flux_preprocess(test_white_flux, metadata),
        "test_reference_a": restore_current(test_white_current, metadata),
        "test_prediction_a": predictions[:test_count],
        "test_lut_prediction_a": lut_predictions[:test_count],
        "test_lut_in_domain": lut_valid[:test_count],
        "test_white_mae": white_mae,
        "best_epoch": best_epoch,
    }
    start = test_count
    for profile, filename in ((paper, "theta0_validation.mat"), (local, "theta0_validation_local.mat")):
        fields, flux, _ = profile
        end = start + len(flux)
        section = slice(start, end)
        print(f"{fields['trajectory_description']}: FEA valid {direct_valid[section].sum()}/{len(flux)}, "
              f"inverse LUT valid {lut_valid[section].sum()}/{len(flux)}")
        save_data(output_dir / filename, {
            **common,
            **fields,
            "trace_prediction_a": predictions[section],
            "trace_lut_prediction_a": lut_predictions[section],
            "trace_lut_in_domain": lut_valid[section],
        })
        start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--grid-size", type=int, default=55, help="Inverse LUT nodes per whitened flux axis")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if args.grid_size < 2 or args.batch_size < 1:
        parser.error("--grid-size must be at least 2 and --batch-size must be positive")
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    export(args.run_dir, args.output_dir, args.grid_size, torch.device(device_name), args.batch_size)


if __name__ == "__main__":
    main()
