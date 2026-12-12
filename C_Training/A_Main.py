import time
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from A_Model import Find_iLUT_NN_Model

def load_one_angle(mat_dir: Path, Data_Type: str, angle_i: int):
    f = mat_dir / f"Data_HD_ML_White_{Data_Type}_COMBINE_{angle_i}.mat"

    if not f.exists():
        raise FileNotFoundError(f"Missing MAT: {f}")

    print(f"\n✅ Loading: {f.name}")

    Lam = None
    I = None

    mat = loadmat(
        str(f),
        squeeze_me=True,
        struct_as_record=False
    )
    if "MotData" not in mat:
        raise KeyError(f"'MotData' not found in MAT file: {f}")
    
    MotData = mat["MotData"]
    if not hasattr(MotData, "Lam_Mat") or not hasattr(MotData, "I_Mat"):
        raise KeyError(
            "MotData exists, but Lam_Mat or I_Mat field is missing."
        )
    Lam = MotData.Lam_Mat
    I   = MotData.I_Mat

    Lam = np.asarray(Lam, dtype=np.float32)
    I   = np.asarray(I,   dtype=np.float32)

    print(f"✅ Loaded Lam={Lam.shape}, I={I.shape}")
    return Lam, I


def main():
    # ------------------------------------------------------------
    # 1. Project directory setting
    # ------------------------------------------------------------

    py_dir = Path(__file__).resolve().parent
    project_root = py_dir.parent

    mat_dir = project_root / "B_Whitening" / "B_OUTFILE"
    Data_Type = "Normal"

    ckpt_dir = py_dir / "C2_PARAMETERS"
    ckpt_dir.mkdir(exist_ok=True)

    # summary log
    out_dir = py_dir / "C3_SUMMARY"
    out_dir.mkdir(exist_ok=True)

    print("✅ Python 폴더:", py_dir)
    print("✅ Project Root :", project_root)
    print("✅ MAT 데이터 폴더:", mat_dir)
    print("✅ 현재 작업 디렉토리(CWD):", Path.cwd())

    # ------------------------------------------------------------
    # 2. Training configuration 
    # ------------------------------------------------------------

    MODEL_SWEEPS = [
        {"num_layers": 6, "num_neurons": 768,  "dropout_rate": 0.0},        
    ]

    # Number of samples used for validation and test split.
    VAL_N = 5000
    TEST_N = 5000
    SPLIT_SEED = 123

    # Learning rate setting
    # k==0: higher LR (initial training)
    LR_K0 = 5e-4
    
    # k>0 : lower LR (fine-tune)
    LR_KN = 5e-5

    # Epochs
    EPOCHS_K0 = 10000
    EPOCHS_KN = 2000
    # EPOCHS_K0 = 5
    # EPOCHS_KN = 5

    # Batch
    BATCH = 2048

    # ReduceLROnPlateau scheduler setting
    SCHED_PAT = 50
    SCHED_FACTOR = 0.7
    LR_MIN = 1e-6

    # Early stop condition after the learning rate reaches LR_MIN.
    STOP_MINLR_STALL = 100
    STOP_TRAIN_LOSS = 0.0011

    # base tag
    RUN_TAG = "TORCH_SPEC"

    summary_csv = out_dir / f"summary_{RUN_TAG}.csv"
    write_header = not summary_csv.exists()

    with open(summary_csv, "a", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)

        if write_header:
            w.writerow([
                "run_tag", "num_layers", "num_neurons", "dropout_rate",
                "k", "resume_from",
                "lr", "epochs_ran", "time_s",
                "best_val", "best_test", "stop_reason",
                "best_ckpt_full", "loss_csv",
            ])

        # K_LIST = list(range(0, 11))
        K_LIST = list(range(0, 1))

        for model_cfg in MODEL_SWEEPS:
            num_layers = int(model_cfg["num_layers"])
            num_neurons = int(model_cfg["num_neurons"])
            dropout_rate = float(model_cfg.get("dropout_rate", 0.0))

            # tag
            drop_tag = str(dropout_rate).replace(".", "p")
            model_name = f"L{num_layers}_W{num_neurons}_DO{drop_tag}"
            run_tag_model = f"{RUN_TAG}_{model_name}"

            print("\n################################################")
            print(f"### SWEEP START | {run_tag_model}")
            print("################################################\n")

            for k in K_LIST:
                angle_i = k + 1
                Lam, I = load_one_angle(mat_dir, Data_Type, angle_i)

                # -------------------------
                # Initialize from previous-angle checkpoint
                # -------------------------
                resume_from = None
                if k > 0:
                    cand1 = ckpt_dir / f"MC_Train_{Data_Type}_{k-1}_11_{run_tag_model}_BEST_FULL.pth"
                    
                    if cand1.exists():
                        resume_from = str(cand1)

                lr = LR_K0 if (k == 0) else LR_KN
                epochs = EPOCHS_K0 if (k == 0) else EPOCHS_KN

                print("\n===============================================")
                print(f"   TRAIN k={k} | Data_Type={Data_Type}")
                print(f"   model: L={num_layers}, W={num_neurons}, DO={dropout_rate}")
                print(f"   run_tag: {run_tag_model}")
                print(f"   resume_ckpt: {resume_from}")
                print(f"   lr={lr} | batch={BATCH} | epochs={epochs}")
                print("===============================================\n")

                t0 = time.time()
                ret = Find_iLUT_NN_Model(
                    Data_Lam=Lam,
                    Data_I=I,
                    k=k,
                    Data_Type=Data_Type,
                    run_tag=run_tag_model,
                    resume_ckpt=resume_from,
                    epochs=epochs,
                    batch_size=BATCH,
                    lr=lr,
                    VAL_N=VAL_N,
                    TEST_N=TEST_N,
                    split_seed=SPLIT_SEED,
                    use_amp=True,
                    scheduler_patience=SCHED_PAT,
                    scheduler_factor=SCHED_FACTOR,
                    lr_min=LR_MIN,
                    earlystop_train_loss=STOP_TRAIN_LOSS,
                    stop_on_min_lr_patience=STOP_MINLR_STALL,
                    num_layers=num_layers,
                    num_neurons=num_neurons,
                    dropout_rate=dropout_rate,
                )
                dt = time.time() - t0

                w.writerow([
                    run_tag_model, num_layers, num_neurons, dropout_rate,
                    k, resume_from,
                    lr, ret.get("epochs_ran"), dt,
                    ret.get("best_val"), ret.get("best_test"), ret.get("stop_reason"),
                    ret.get("best_ckpt_full_path"), ret.get("csv_path"),
                ])
                fp.flush()

                print("\n✅ DONE")
                print(f"  stop_reason={ret.get('stop_reason')}")
                print(f"  best_val={ret.get('best_val')} | best_test={ret.get('best_test')}")
                print(f"  best_full={ret.get('best_ckpt_full_path')}")
                print(f"  loss_csv={ret.get('csv_path')}")
                print("------------------------------------------------\n")

    print(f"\n✅ Summary saved: {summary_csv}")

if __name__ == "__main__":
    main()