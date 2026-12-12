"""Export sparse inverse-LUT vertices and query coordinates for Simulink."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from A_Inference import load_best_full_ckpt, predict_white_currents
from Export_Theta0_Validation import (
    OPTIMIZERS,
    OUTPUT_DIR,
    RUN_DIR,
    SPLIT_SEED,
    WHITE_FILE,
    lut_stencil,
    make_trajectory,
    read_runs,
    restore_current,
    save_data,
    split_train_val_test,
)


def export(run_dir, output_file, reference_dir, device, batch_size):
    run_dir = run_dir.resolve()
    runs, seeds = read_runs(run_dir)
    metadata = loadmat(WHITE_FILE, squeeze_me=True, struct_as_record=False)["MotData"]
    if np.asarray(metadata.Thetar_In1).flat[0] != 0.0:
        raise ValueError("Whitening source must start at theta=0 degrees")

    _, _, test_index = split_train_val_test(len(metadata.Lam_Mat), 5000, 5000, SPLIT_SEED)
    test = metadata.Lam_Mat[test_index]
    _, paper, paper_signs = make_trajectory(
        metadata, "Paper", 20, 1600, -160, 0.2, (0.0, 0.2), (0.09, 0.11),
    )
    _, local, local_signs = make_trajectory(
        metadata, "Local project", 8, 800, -170, 0.5, (0.1, 0.3), (0.188, 0.212),
    )
    query = np.concatenate((test, paper, local))
    signs = np.concatenate((np.ones_like(test), paper_signs, local_signs))

    paper_reference = loadmat(reference_dir / "theta0_validation.mat")
    local_reference = loadmat(reference_dir / "theta0_validation_local.mat")
    mode_names = np.array([name.split(" ", 1)[0] for name in OPTIMIZERS], dtype=object)
    grid_size = paper_reference["lut_grid_size"].item()
    for reference in (paper_reference, local_reference):
        reference_modes = [name.item() for name in reference["optimizer_names"].ravel()]
        np.testing.assert_array_equal(reference["seeds"].ravel(), seeds)
        np.testing.assert_array_equal(reference_modes, mode_names)
        np.testing.assert_array_equal(reference["test_index_matlab"].ravel(), test_index + 1)
        if reference["theta_deg"].item() != 0 or reference["lut_grid_size"].item() != grid_size:
            raise ValueError("Validation reference has a different angle or grid size")

    valid, vertices, corner_index, weights = lut_stencil(query, grid_size)
    expected_mask = np.concatenate((paper_reference["test_lut_in_domain"].ravel(),
                                    paper_reference["trace_lut_in_domain"].ravel(),
                                    local_reference["trace_lut_in_domain"].ravel()))
    np.testing.assert_array_equal(valid, expected_mask)
    expected = np.concatenate((paper_reference["test_lut_prediction_a"],
                               paper_reference["trace_lut_prediction_a"],
                               local_reference["trace_lut_prediction_a"]))[valid]

    cell_corners, cell_id = np.unique(corner_index, axis=0, return_inverse=True)
    corner_bits = np.array(list(product((0, 1), repeat=4)))
    fractions = np.clip(weights @ corner_bits, 0.0, 1.0)
    lookup_query = np.column_stack((fractions, cell_id + 1))
    table_shape = (2, 2, 2, 2, len(cell_corners), 4)
    lookup_table = np.empty((*table_shape, len(seeds), len(mode_names)), dtype=np.float32)
    reconstructed_weights = np.prod(
        np.where(corner_bits, fractions[:, None, :], 1.0 - fractions[:, None, :]), axis=2,
    )
    max_delta = 0.0
    for mode, label in enumerate(OPTIMIZERS):
        for replicate, seed in enumerate(seeds):
            row = runs[label, seed]
            path = (run_dir / row["checkpoint"]).resolve()
            if not path.is_relative_to(run_dir):
                raise ValueError(f"Checkpoint is outside the benchmark directory: {path}")
            model = load_best_full_ckpt(path, device, expected_epoch=int(row["best_epoch"]))
            vertices_white = predict_white_currents(model, vertices, device, batch_size)
            # Flatten the four corner axes in dss, qss, drs, qrs order before appending the cell axis.
            table = vertices_white[cell_corners.T].reshape(table_shape)
            lookup_table[..., replicate, mode] = table

            # Verify the table and fractions that Simulink will receive rather than the original stencil.
            cell_predictions = table.reshape(16, len(cell_corners), 4)[:, cell_id].transpose(1, 0, 2)
            white = np.einsum("ij,ijk->ik", reconstructed_weights, cell_predictions)
            physical = restore_current(white, metadata) * signs[valid]
            offline = expected[:, :, replicate, mode]
            np.testing.assert_allclose(physical, offline, rtol=7e-6, atol=1e-3,
                                       err_msg=f"Simulink LUT input mismatch for {label}, seed {seed}")
            max_delta = max(max_delta, float(np.max(np.abs(physical - offline))))

    save_data(output_file, {
        "theta_deg": 0,
        "lut_grid_size": grid_size,
        "lookup_query": lookup_query,
        "lookup_table": lookup_table,
        "lookup_row": np.flatnonzero(valid) + 1,
        "restore_signs": signs[valid],
        "current_inverse_whitening": metadata.W_I.astype(np.float64),
        "current_mean": metadata.Mean_I.astype(np.float64),
        "current_std": metadata.Std_I.astype(np.float64),
        "row_counts": [len(test), len(paper), len(local)],
        "test_index_matlab": test_index + 1,
        "seeds": seeds,
        "optimizer_names": mode_names[None, :],
    })
    print(f"{valid.sum():,} valid queries, {len(cell_corners):,} occupied inverse-LUT cells, "
          f"{len(vertices):,} inferred vertices, max offline difference {max_delta:.6g} A")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output-file", type=Path, default=OUTPUT_DIR / "theta0_simulink_inputs.mat")
    parser.add_argument("--reference-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    export(args.run_dir, args.output_file, args.reference_dir, torch.device(device), args.batch_size)


if __name__ == "__main__":
    main()
