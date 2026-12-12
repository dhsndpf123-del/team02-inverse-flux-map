# Optimizer Comparison for an Induction Motor Inverse Flux Map

Team 02 · Seunghyun Park and Nuel Oh · UNIST Optimization for AI

We compare momentum SGD, Adam, AdamW, and sharpness-aware minimization (SAM) with Adam on a fixed-angle inverse flux map. The network estimates stator and rotor dq currents from four finite element analysis (FEA) flux-linkage components. At a rotor angle of 0°, Adam had the lowest mean held-out MAE (0.01158 in whitened current coordinates). SAM reduced the measured validation MAE increase by 28.4% relative to Adam at a common parameter perturbation radius of 0.005. Adam and AdamW had about 1% average normalized RMS current error in the reference Simulink trajectory.

## Inspect the report results

| Location | Contents |
| --- | --- |
| [results/theta0](results/theta0) | Per-seed benchmark and pilot CSVs, epoch histories, linear convergence, and sharpness measurements |
| [results/simulink/paper](results/simulink/paper) | Reference trajectory current errors and RMS/peak plots |
| [results/simulink/local](results/simulink/local) | Alternate trajectory current errors and RMS/peak plots |

The archived benchmark is `2026-11-24_theta0_sharpness`. In each Simulink summary, use the rows with `Dataset = Trajectory in LUT domain` and `Inference = Interpolated LUT`. The report's channel RMS values are in `mean_RMSE_percent_base`. `Samples` counts supported time points and `AvailableSamples` counts the full trajectory. The separate peak plots show the maximum over all three seeds and supported time points. The linear summary JSON omits machine-specific library paths.

## Set up the environment

Run the commands below from the repository root. Use Python 3.11. For neural training, install CUDA-enabled PyTorch compatible with your driver and GPU. The verification environment used Python 3.11.9, PyTorch 2.14.1 with CUDA 13.2, and an NVIDIA RTX 4060. Install the remaining dependencies and check CUDA availability.

```sh
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The training command requires CUDA for mixed precision. For MATLAB-only and Simulink verification, use MATLAB R2025a. The Simulink replay also needs Simulink.

## Rebuild training plots from the archived results

This step uses the bundled CSVs and histories and needs no FEA data, checkpoints, or GPU. Run it once into a fresh directory to preserve the archived figures.

```sh
python -c "import shutil; shutil.copytree('results/theta0', 'runs/archived-plots')"
python C_Training/plot_optimizer_comparison.py runs/archived-plots
python C_Training/plot_sharpness_comparison.py runs/archived-plots
```

The commands regenerate `optimizer_summary.csv`, `optimizer_comparison.png`, `mlp_convergence_compact.png`, and `sharpness_comparison.png`.

## Rerun the experiments with the team data

Obtain the processed MAT files from Team 02 and put them at these paths. The hashes identify the files used for the archived benchmark. The first file is sufficient for training, convex convergence, and sharpness. Both are required for motor verification.

| Repository-relative path | Bytes | SHA-256 |
| --- | ---: | --- |
| `B_Whitening/B_OUTFILE/Data_HD_ML_White_Normal_COMBINE_1.mat` | 20,695,751 | `db1f8e9f379231861a032c8102c5598e03c8bbab8daa38b4d37286fa7235ab27` |
| `A_FEA_Dataprocess/A1_DenseFEA_MATFILE/A5_DenseFEA_ITP55_1_11.mat` | 23,907,571 | `7020b312bcfd35c266170912818b9ca6102faf58be5b8e424a4b89289e7871f9` |

The repository contains source and aggregate results. The processed MAT files are external inputs, and the training stage generates the checkpoints. There are 725,452 processed pairs. The fixed split with seed 123 assigns 715,452 to training and 5,000 each to validation and test.

### Linear and neural convergence

```sh
python C_Training/A_Linear_Convergence_Baseline.py runs/linear
python C_Training/A_Optimizer_Comparison.py --pilot-epochs 10 --epochs 40 --output-dir runs/theta0
python C_Training/plot_optimizer_comparison.py runs/theta0
```

The linear run writes the loss-gap and parameter-distance histories, plus exact spectral predictions and sufficient bounds. The expected loss-gap target is reached after 32 updates. The 1% and 0.1% parameter-distance targets are reached after 41 and 64 updates. Timing varies by machine.

The neural run uses batch size 2,048 and a five-hidden-layer SiLU MLP with width 768. Twelve pilot runs use seed 2026 and select the lowest validation MAE for each optimizer. The selected settings are rerun at seeds 123, 456, and 789. Each output row points to its history and the best validation checkpoint. Run settings and search grids are in `A_Optimizer_Comparison.py`, and selected settings from the archived run are in `results/theta0/optimizer_summary.csv`. Choose a fresh `--output-dir` for each rerun. GPU and library differences can change wall-clock times and floating-point results.

### Local sensitivity of trained weights

```sh
python C_Training/A_Evaluate_Sharpness.py runs/theta0 --radii 0.001 0.005 0.010 --steps 10 --search-seed 20261124
python C_Training/plot_sharpness_comparison.py runs/theta0 --primary-radius 0.005
```

Each of the 12 saved checkpoints is evaluated on the fixed validation set. Three shared starts, including zero, are searched at each radius. The script records the largest observed validation MAE and its increase over the clean checkpoint. Reuse the checkpoint directory produced by training so the CSV paths resolve.

### Current reconstruction

```sh
python D_Inference/Export_Theta0_Validation.py --run-dir runs/theta0 --grid-size 55
python D_Inference/Export_Theta0_Simulink_Inputs.py --run-dir runs/theta0
```

The exporters write the two trajectory files and Simulink interpolation data to `D_Inference/D2_Theta0_Validation`. The inverse LUT uses a 55-node grid per whitened flux axis. Only the corner nodes used by the tested queries are evaluated.

Run this from the repository root in MATLAB to reproduce the Simulink metrics and standalone RMS/peak plots.

```matlab
Run_Theta0_Simulink(0, 'both', 'off', [], [7 8]);
```

The reference profile is 10 Hz with stator and rotor amplitudes of 20 A and 1,600 A, a rotor phase offset of −160°, and a 0.2 s duration. The alternate profile is 8 A and 800 A, −170°, and 0.5 s. Both sample at 0.1 ms. The archived support is 1,779/2,001 and 5,001/5,001 time points, respectively. Results are written under `D_Inference/D2_Theta0_Validation/simulink` and `simulink_local`.

With MATLAB alone, inspect the reference trajectory using the interpolated outputs from Python.

```matlab
Validate_Theta0_Optimizers(0, [], [], 'off');
```

### Optional FEA map preparation

For map construction, supply the ten original current/flux export pairs. For each index `k` from 1 through 10, place `A2_LFA_filtered_data_for_tab.csv` under `A_FEA_Dataprocess/thetarm_<k>_10/A2_Tabfile/` and `A3_DenseFEA_thetaPU_<k>_10_Data.csv` under the corresponding `A3_DenseFEA_Result/` directory. The portable MATLAB script reproduces the project’s spline interpolation and writes the 55- and 81-point-per-axis intermediate maps. Use the first angle as the periodic endpoint for whitening.

```matlab
addpath('A_FEA_Dataprocess');
for k = 1:10
    A3_A4_A5_Dataprocess_ITP_SPL(k);
end
data = fullfile('A_FEA_Dataprocess', 'A1_DenseFEA_MATFILE');
copyfile(fullfile(data, 'A5_DenseFEA_SYM_ITP81_1_11.mat'), ...
         fullfile(data, 'A5_DenseFEA_SYM_ITP81_11_11.mat'));
run(fullfile('B_Whitening', 'RUN_PCA_Whitening_ITP_SPL.m'));
```

Whitening uses the complete eleven-angle grid and substantial memory. The two exact processed MAT files above are the direct inputs for the fixed-angle benchmark. Current reconstruction is evaluated within the FEA and LUT support of the prescribed fixed-angle trajectories.
