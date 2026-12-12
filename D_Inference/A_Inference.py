from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import hdf5storage
from scipy.io import loadmat

# ============================================================
# 0) MotData 
# ============================================================
class MotData:
    pass

# ============================================================
# 1) Torch model definition
#    - Must match training model exactly
# ============================================================

# 학습 코드(A_Model.py)와 구조 일치:
#   tangent / branch 없음, 단일 MLP, SiLU
#   4 -> 768 -> 768 -> 768 -> 768 -> 768 -> 4  (num_layers=6, 총 2,369,284 params)
#   state_dict key: net.net.{0,2,4,6,8,10}.weight/bias

class BranchMLP(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=6, num_neurons=768, dropout_rate=0.0):
        super().__init__()

        layers = []
        curr_dim = in_dim

        # num_layers=6 means:
        # hidden Linear layers = num_layers - 1
        # output Linear layer = 1
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(curr_dim, num_neurons))
            layers.append(nn.SiLU())                  # 학습과 동일 (A_Model.py: SiLU)
            if dropout_rate and dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            curr_dim = num_neurons

        layers.append(nn.Linear(curr_dim, out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):
    def __init__(self, num_layers=6, num_neurons=768, dropout_rate=0.0):
        super().__init__()
        # x: [B, 4] = [lambda_dss, lambda_qss, lambda_drs, lambda_qrs]
        # y: [B, 4] = [idss, iqss, idrs, iqrs]
        self.net = BranchMLP(
            in_dim=4,
            out_dim=4,
            num_layers=num_layers,
            num_neurons=num_neurons,
            dropout_rate=dropout_rate,
        )

    def forward(self, x):
        return self.net(x)


def Create_Model(num_layers=6, num_neurons=768, dropout_rate=0.0):
    return MLP(
        num_layers=num_layers,
        num_neurons=num_neurons,
        dropout_rate=dropout_rate
    )


# ============================================================
# 2) Torch checkpoint loader
# ============================================================

def load_best_full_ckpt(
    ckpt_path: Path,
    device: torch.device,
    num_layers=6,
    num_neurons=768,
    dropout_rate=0.0,
    *,
    expected_epoch=None,
):

    ckpt_path = Path(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint must be a dict, but got {type(ckpt)}")

    if "model" not in ckpt:
        raise KeyError(f"'model' key not found in checkpoint: {ckpt_path}")

    if expected_epoch is not None and ckpt.get("epoch") != expected_epoch:
        raise ValueError(f"Checkpoint epoch disagrees with benchmark.csv: {ckpt_path}")

    config = {"num_layers": num_layers, "num_neurons": num_neurons, "dropout_rate": dropout_rate}
    config.update(ckpt.get("model_config", {}))
    model = Create_Model(**config)
    model.load_state_dict(ckpt["model"], strict=True)

    model.to(device)
    model.eval()

    print(f"Loaded checkpoint: {ckpt_path.name}")

    return model


def find_best_full_ckpt_for_k(
    ckpt_dir: Path,
    k: int,
    Data_Type: str,
    run_tag_model: str,
) -> Path:
    """
    Find BEST_FULL checkpoint for a given angle index k.

    Expected filename:
        MC_Train_{Data_Type}_{k}_11_{run_tag_model}_BEST_FULL.pth
    """

    ckpt_dir = Path(ckpt_dir)

    ckpt_path = ckpt_dir / (
        f"MC_Train_{Data_Type}_{k}_11_"
        f"{run_tag_model}_BEST_FULL.pth"
    )

    if not ckpt_path.exists():
        raise FileNotFoundError(f"BEST_FULL checkpoint not found: {ckpt_path}")

    return ckpt_path


# ============================================================
# 4) Inference 
# ============================================================

@torch.inference_mode()
def predict_white_currents(model, flux, device, batch_size=8192, use_fp16=False, show_progress=False):
    """Infer [ds, qs, dr, qr] whitened currents from preprocessed flux rows."""
    flux = np.ascontiguousarray(flux, dtype=np.float32)
    prediction = np.empty((len(flux), 4), dtype=np.float32)
    batches = (len(flux) + batch_size - 1) // batch_size
    for batch, start in enumerate(range(0, len(flux), batch_size), start=1):
        stop = min(start + batch_size, len(flux))
        inputs = torch.from_numpy(flux[start:stop]).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_fp16 and device.type == "cuda"):
            prediction[start:stop] = model(inputs).float().cpu().numpy()
        if show_progress:
            print(f"Batch {batch}/{batches}")
    return prediction


def Inference(
    N,
    Min,
    Max,
    Size_dq2,
    Data_Type,
    ckpt_dir,
    half_w,
    tol0=1e-12,
    batch_size=800_000,
    use_fp16=False,
    num_layers=6,
    num_neurons=768,
    dropout_rate=0.0,
    RUN_TAG="TORCH_SPEC",
):
    # =======================================================
    # (A) Generate lambda_w grid
    # =======================================================
    tmp_s = np.linspace(Min, Max, num=Size_dq2, dtype=np.float32)
    tmp_r = np.linspace(Min, Max, num=Size_dq2, dtype=np.float32)

    Lamdss1, Lamqss1, Lamdrs1, Lamqrs1 = np.meshgrid(
        tmp_s, tmp_s, tmp_r, tmp_r,
        indexing="ij"
    )

    Size_Mat = np.reshape(Lamdss1, -1).shape + (1,)

    # Lam_Mat: (Size_dq2^4, 4)
    # Each row: [lamdss_w, lamqss_w, lamdrs_w, lamqrs_w]
    Lam_Mat = Lamdss1.reshape(Size_Mat)
    Lam_Mat = np.append(Lam_Mat, Lamqss1.reshape(Size_Mat), axis=1)
    Lam_Mat = np.append(Lam_Mat, Lamdrs1.reshape(Size_Mat), axis=1)
    Lam_Mat = np.append(Lam_Mat, Lamqrs1.reshape(Size_Mat), axis=1)

    del Lamdss1, Lamqss1, Lamdrs1, Lamqrs1

    N_Lam = len(Lam_Mat)
    print(f"Lam_Mat = {Lam_Mat.shape} | N_Lam={N_Lam}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # =======================================================
    # (B) Inference for each theta index
    # =======================================================
    Out_Mat = None
    ckpt_dir = Path(ckpt_dir)

    drop_tag = str(dropout_rate).replace(".", "p")
    model_name = f"L{num_layers}_W{num_neurons}_DO{drop_tag}"
    run_tag_model = f"{RUN_TAG}_{model_name}"


    for i in range(N):
        ckpt_path = find_best_full_ckpt_for_k(
        ckpt_dir=ckpt_dir,
        k=i,
        Data_Type=Data_Type,
        run_tag_model=run_tag_model,
        )
        print(f"\n=== k={i} | ckpt={ckpt_path.name} ===")

        Model = load_best_full_ckpt(
            ckpt_path=ckpt_path,
            device=device,
            num_layers=num_layers,
            num_neurons=num_neurons,
            dropout_rate=dropout_rate,
        )

        pred_full = predict_white_currents(Model, Lam_Mat, device, batch_size, use_fp16, show_progress=True)

        if i == 0:
            Shape1 = pred_full.shape + (1,)          # (N_Lam, 4, 1)
            Out_Mat = np.reshape(pred_full, Shape1)
        else:
            Shape1 = pred_full.shape + (1,)          # (N_Lam, 4, 1)
            Out_Mat = np.append(
                Out_Mat,
                np.reshape(pred_full, Shape1),
                axis=2
            )

        del Model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return Out_Mat


# ============================================================
# 5) Post_Whitening / reshape to LUT form
# ============================================================

def Post_Whitening(Mat, Data, N, Size_dq2):
    Size_s = Size_dq2
    Size_r = Size_dq2

    lamdss_tmp = np.linspace(-1, 1, num=Size_s, dtype=np.float32)
    lamqss_tmp = np.linspace(-1, 1, num=Size_s, dtype=np.float32)
    lamdrs_tmp = np.linspace(-1, 1, num=Size_s, dtype=np.float32)
    lamqrs_tmp = np.linspace(-1, 1, num=Size_s, dtype=np.float32)

    # lambda_w grid axis
    Data.Lamdss_In2 = lamdss_tmp
    Data.Lamqss_In2 = lamqss_tmp
    Data.Lamdrs_In2 = lamdrs_tmp
    Data.Lamqrs_In2 = lamqrs_tmp

    # Mat: (N_Lam, 4, N_theta)
    # reshape to: (Size_s, Size_s, Size_r, Size_r, N_theta)
    Idss_tmp = np.reshape(Mat[:, 0, :], (Size_s, Size_s, Size_r, Size_r, N)).astype(np.float32)
    Iqss_tmp = np.reshape(Mat[:, 1, :], (Size_s, Size_s, Size_r, Size_r, N)).astype(np.float32)
    Idrs_tmp = np.reshape(Mat[:, 2, :], (Size_s, Size_s, Size_r, Size_r, N)).astype(np.float32)
    Iqrs_tmp = np.reshape(Mat[:, 3, :], (Size_s, Size_s, Size_r, Size_r, N)).astype(np.float32)

    Data.Idss_Out2 = Idss_tmp[:, :, :, :, :]
    Data.Iqss_Out2 = Iqss_tmp[:, :, :, :, :]
    Data.Idrs_Out2 = Idrs_tmp[:, :, :, :, :]
    Data.Iqrs_Out2 = Iqrs_tmp[:, :, :, :, :]

    return Data


def load_preprocess_metadata_meta(half_mat_path: str):
    half_mat_path = str(half_mat_path)

    meta = {}

    mat = loadmat(
        half_mat_path,
        squeeze_me=True,
        struct_as_record=False
    )
    if "MotData" not in mat:
        raise KeyError(f"'MotData' not found in MAT file: {half_mat_path}")
    md = mat["MotData"]
    def r(name):
        if not hasattr(md, name):
            raise KeyError(f"Missing field in HALF mat: {name}")
        return getattr(md, name)
    # for py =======================================================
    meta["W_Lam"]    = np.asarray(r("W_Lam"), dtype=np.float32)
    meta["W_I"]      = np.asarray(r("W_I"), dtype=np.float32)
    meta["PostW"]    = np.asarray(r("PostW"), dtype=np.float32)
    # meta["W_Lam"]    = np.asarray(r("W_Lam"), dtype=np.float32).T
    # meta["W_I"]      = np.asarray(r("W_I"), dtype=np.float32).T
    meta["Std_Lam"]  = np.asarray(r("Std_Lam"), dtype=np.float32).squeeze()
    meta["Mean_Lam"] = np.asarray(r("Mean_Lam"), dtype=np.float32).squeeze()
    meta["Std_I"]    = np.asarray(r("Std_I"), dtype=np.float32).squeeze()
    meta["Mean_I"]   = np.asarray(r("Mean_I"), dtype=np.float32).squeeze()
    meta["Idss_In1"] = np.asarray(r("Idss_In1"), dtype=np.float32).squeeze()
    meta["Iqss_In1"] = np.asarray(r("Iqss_In1"), dtype=np.float32).squeeze()
    meta["Idrs_In1"] = np.asarray(r("Idrs_In1"), dtype=np.float32).squeeze()
    meta["Iqrs_In1"] = np.asarray(r("Iqrs_In1"), dtype=np.float32).squeeze()
    meta["Thetar_In1"] = np.asarray(r("Thetar_In1"), dtype=np.float32).squeeze()

    # --------------------------------------------------------
    # Shape cleanup
    # --------------------------------------------------------
    meta["W_Lam"] = np.asarray(meta["W_Lam"], dtype=np.float32)
    meta["W_I"]   = np.asarray(meta["W_I"], dtype=np.float32)

    print(meta["W_Lam"])
    print(meta["W_I"])
    
    if meta["W_Lam"].shape != (5, 5):
        raise ValueError(f"W_Lam shape={meta['W_Lam'].shape}, expected (5,5)")

    if meta["W_I"].shape != (4, 4):
        raise ValueError(f"W_I shape={meta['W_I'].shape}, expected (4,4)")

    return meta

# ============================================================
# 7) main 
# ============================================================

def main():
    # --------------------------------------------------------
    # Basic settings
    # --------------------------------------------------------
    Size_t = 11
    Size_dq2 = 55
    Data_Type = "Normal"

    # Must match training main
    NUM_LAYERS = 6
    NUM_NEURONS = 768
    DROPOUT_RATE = 0.0
    RUN_TAG = "TORCH_SPEC"     # 학습 main의 RUN_TAG와 동일하게

    # --------------------------------------------------------
    # Path settings
    # --------------------------------------------------------
    py_dir = Path(__file__).resolve().parent
    project_root = py_dir.parent

    ckpt_dir = project_root / "C_Training" / "C2_PARAMETERS"
    out_mat = project_root / "D_Inference" / "D1_iLUT" / "iLUT_TORCH.mat"
    rated_meta = (project_root/ "B_Whitening"/ "B_OUTFILE"/ "Data_HD_ML_White_Normal_COMBINE_1.mat")

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------
    rated_w = load_preprocess_metadata_meta(rated_meta)

    # Define output struct
    MotData_Out = MotData()

    # --------------------------------------------------------
    # 1) Inference
    # --------------------------------------------------------
    Out_Mat = Inference(
        N=Size_t,
        Min=-1,
        Max=1,
        Size_dq2=Size_dq2,
        Data_Type=Data_Type,
        ckpt_dir=ckpt_dir,
        half_w=rated_w,
        tol0=1e-12,
        batch_size=500_000,     # 폭 768 FP32: 층당 활성값 ≈ 500k*768*4B = 1.5GB
        use_fp16=False,
        num_layers=NUM_LAYERS,
        num_neurons=NUM_NEURONS,
        dropout_rate=DROPOUT_RATE,
        RUN_TAG=RUN_TAG,
    )

    # --------------------------------------------------------
    # 2) Post process
    # --------------------------------------------------------
    MotData_Out = Post_Whitening(
        Mat=Out_Mat,
        Data=MotData_Out,
        N=Size_t,
        Size_dq2=Size_dq2
    )

    # --------------------------------------------------------
    # 3) Save metadata
    # --------------------------------------------------------
    MotData_Out.Idss_In1 = rated_w["Idss_In1"]
    MotData_Out.Iqss_In1 = rated_w["Iqss_In1"]
    MotData_Out.Idrs_In1 = rated_w["Idrs_In1"]
    MotData_Out.Iqrs_In1 = rated_w["Iqrs_In1"]
    MotData_Out.Thetar_In1 = rated_w["Thetar_In1"]

    # MATLAB convention: transpose before save
    MotData_Out.W_Lam = rated_w["W_Lam"]
    MotData_Out.W_I = rated_w["W_I"]
    # MotData_Out.W_Lam = rated_w["W_Lam"].transpose()
    # MotData_Out.W_I = rated_w["W_I"].transpose()
    MotData_Out.PostW = rated_w["PostW"]
    MotData_Out.Std_Lam = rated_w["Std_Lam"]
    MotData_Out.Std_I = rated_w["Std_I"]
    MotData_Out.Mean_Lam = rated_w["Mean_Lam"]
    MotData_Out.Mean_I = rated_w["Mean_I"]

    # normalized theta axis for generated iLUT
    MotData_Out.Thetar_In2 = np.linspace(-1, 1, num=Size_t, dtype=np.float32)

    # --------------------------------------------------------
    # 4) Save .mat file
    # --------------------------------------------------------
    p = Path(out_mat)

    if p.exists():
        p.unlink()

    p.parent.mkdir(parents=True, exist_ok=True)

    MotData_dict = {
        k: getattr(MotData_Out, k)
        for k in MotData_Out.__dict__.keys()
    }

    hdf5storage.savemat(
        out_mat,
        {"MotData": MotData_dict},
        format="7.3",
        matlab_compatible=True,
        store_python_metadata=False
    )

    print("Saved:", out_mat)


if __name__ == "__main__":
    main()
