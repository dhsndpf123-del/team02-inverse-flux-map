import time
import csv
import math
from pathlib import Path
from contextlib import nullcontext

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler

if __package__:
    from .sam_optimizer import sam_step
else:
    from sam_optimizer import sam_step

def _to_cpu_state_dict(sd: dict):
    return {k: v.detach().cpu() for k, v in sd.items()}

@torch.no_grad()
def _eval_mae(model, x, y, device):
    model.eval()
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    pred = model(x)
    return torch.mean(torch.abs(pred - y)).item()

def _batch_mae(model, x, y, amp_ctx):
    with amp_ctx:
        return torch.mean(torch.abs(model(x) - y))

def _make_optimizer(model, name, lr, weight_decay, momentum, fused):
    options = dict(lr=lr, weight_decay=weight_decay, fused=fused)
    if name == "sgd":
        return optim.SGD(model.parameters(), momentum=momentum, **options)
    if name in ("adam", "adamw", "sam"):
        optimizer_class = optim.AdamW if name == "adamw" else optim.Adam
        return optimizer_class(model.parameters(), betas=(0.9, 0.999), eps=1e-7, **options)
    raise ValueError(f"Unknown optimizer: {name}")

# =========================
# Early stop: train loss target
# =========================
class TerminateOnLowLossTorch:
    def __init__(self, target_loss: float = 0.0):
        self.target = float(target_loss)

    def should_stop(self, loss: float) -> bool:
        if self.target <= 0.0:
            return False
        try:
            return float(loss) <= self.target
        except Exception:
            return False

# =========================
# Input Feature Builder
# =========================
class InputTangentFeatures(nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def tan_interval(x, a, b):
        # x in [-1, 1]
        # map to [a, b], then apply tan(pi * z)
        z = a + ((x + 1.0) / 2.0) * (b - a)
        return torch.tan(math.pi * z)

    def forward(self, x):
        # x: [B, 4]

        # symmetric tan for iqss, idrs, iqrs
        x_sym = self.tan_interval(x, -0.45, 0.45)   # [B, 4]

        # positive tan for idss
        x_pos = self.tan_interval(x, 0.09, 0.45)    # [B, 4]

        feat_idss = torch.cat([x, x_pos], dim=1)    # [B, 8]
        feat_rest = torch.cat([x, x_sym], dim=1)    # [B, 8]

        return feat_idss, feat_rest

# =========================
# Branch MLP
# =========================
class BranchMLP(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=6, num_neurons=1024, dropout_rate=0.0):
        super().__init__()

        layers = []
        curr_dim = in_dim

        # hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(curr_dim, num_neurons))
            # layers.append(nn.ReLU(inplace=True))
            layers.append(nn.SiLU())
            # layers.append(nn.PReLU(num_parameters=num_neurons, init=0.25))            
            if dropout_rate and dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            curr_dim = num_neurons

        # output layer
        layers.append(nn.Linear(curr_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# =========================
# Single MLP (no tangent / no branch), SiLU
#   4 -> 768 -> 768 -> 768 -> 768 -> 768 -> 4
#   Linear 6개 (hidden 5개), 총 파라미터 2,369,284
# =========================
class MLP(nn.Module):
    def __init__(self, num_layers=6, num_neurons=768, dropout_rate=0.0):
        super().__init__()
        # 출력: [idss, iqss, idrs, iqrs]
        self.net = BranchMLP(
            in_dim=4,
            out_dim=4,
            num_layers=num_layers,
            num_neurons=num_neurons,
            dropout_rate=dropout_rate,
        )

        # bias는 모든 층에서 0으로 초기화
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

def Create_Model(num_layers=6, num_neurons=768, dropout_rate=0.0):
    return MLP(
        num_layers=num_layers,
        num_neurons=num_neurons,
        dropout_rate=dropout_rate
    )

# =========================
# Data split
# =========================
def split_train_val_test(N: int, VAL_N: int, TEST_N: int, seed: int = 123):
    rng = np.random.RandomState(seed)
    idx = np.arange(N)
    rng.shuffle(idx)
    test_idx = idx[:TEST_N]
    val_idx = idx[TEST_N:TEST_N + VAL_N]
    train_idx = idx[TEST_N + VAL_N:]
    return train_idx, val_idx, test_idx

# =========================
# Train function
# =========================
def Find_iLUT_NN_Model(
    Data_Lam, Data_I, k, Data_Type,
    epochs=300,
    batch_size=4096,
    lr=None,
    VAL_N=5000,
    TEST_N=5000,
    split_seed=123,
    use_amp=True,                   # AMP(fp16) 학습 (A_Main 에서도 True 로 전달)
    save_ckpt=True,
    save_csv=True,

    save_min_delta=0.0,
    run_tag=None,
 
    scheduler_patience=3,
    scheduler_factor=0.5,
    lr_min=2e-5,
    earlystop_train_loss=0.0,

    stop_on_min_lr_patience=6,
    resume_ckpt=None,

    num_layers=6,
    num_neurons=768,
    dropout_rate=0.0,
    optimizer_name="adam",
    weight_decay=0.0,
    momentum=0.0,
    sam_rho=0.05,
    test_mode="on_improvement",
    output_dir=None,
    log_every=1,
    best_weights_path=None,
):
    if test_mode not in ("on_improvement", "at_end", "skip"):
        raise ValueError(f"Unknown test mode: {test_mode}")
    if optimizer_name == "sam" and not (math.isfinite(sam_rho) and sam_rho > 0):
        raise ValueError("SAM requires a positive, finite perturbation radius")
    if log_every < 1:
        raise ValueError("log_every must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)        # CPU 스레드 4

    # -------------------------
    # default LR
    # -------------------------
    base_lr = lr if (lr is not None) else 2e-4

    # -------------------------
    # dirs
    # -------------------------
    base_dir = Path(__file__).resolve().parent
    ckpt_dir = Path(output_dir) if output_dir is not None else base_dir / "C2_PARAMETERS"
    loss_dir = ckpt_dir if output_dir is not None else base_dir / "C1_LOSS"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    loss_dir.mkdir(parents=True, exist_ok=True)

    tag = f"_{run_tag}" if run_tag else ""
    best_full_ckpt = ckpt_dir / f"MC_Train_{Data_Type}_{k}_11{tag}_BEST_FULL.pth"

    # -------------------------
    # model init
    # -------------------------
    model = Create_Model(num_layers=num_layers,
    num_neurons=num_neurons,
    dropout_rate=dropout_rate,).to(device)

    print("\n================= TRAIN MODEL =================")
    print("TRAIN MODEL TYPE:", type(model))
    print(model)
    print("Total params:", sum(p.numel() for p in model.parameters()))
    print("=================================================\n")

    # -------------------------
    # Resume
    # -------------------------
    resume_meta = {}
    start_epoch = 1

    optimizer = _make_optimizer(
        model, optimizer_name, base_lr, weight_decay, momentum, device.type == "cuda"
    )
    scaler = GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    # -------------------------
    # Initialize from previous-angle checkpoint
    # -------------------------
    if resume_ckpt is not None:
        try:
            ckpt = torch.load(resume_ckpt, map_location="cpu")

            if isinstance(ckpt, dict) and "model" in ckpt:
                ckpt = ckpt["model"]
                ckpt_type = "BEST_FULL"
            else:
                ckpt_type = "model_only"

            # Load previous best model
            model.load_state_dict(ckpt)

            resume_meta = {
                "resume_path": str(resume_ckpt),
                "ckpt_type": ckpt_type,
                "loaded_model_weights": True,
                "optimizer_loaded": False,
                "scaler_loaded": False,
                "start_epoch": start_epoch,
            }

            print(f"✅ Initialized model from checkpoint: {resume_ckpt}")
            print("   Optimizer, scaler, and epoch were reset.")

        except Exception as e:
            print(f"⚠️ checkpoint load failed: {e}")
            resume_meta = {
                "resume_path": str(resume_ckpt),
                "loaded_model_weights": False,
                "error": str(e),
            }

    # -------------------------
    # data prep
    # -------------------------
    N = Data_Lam.shape[0]
    train_idx, val_idx, test_idx = split_train_val_test(N, VAL_N=VAL_N, TEST_N=TEST_N, seed=split_seed)

    x_train = torch.from_numpy(Data_Lam[train_idx, :].astype(np.float32))
    y_train = torch.from_numpy(Data_I[train_idx, :].astype(np.float32))

    x_val = torch.from_numpy(Data_Lam[val_idx, :].astype(np.float32))
    y_val = torch.from_numpy(Data_I[val_idx, :].astype(np.float32))

    x_test = torch.from_numpy(Data_Lam[test_idx, :].astype(np.float32))
    y_test = torch.from_numpy(Data_I[test_idx, :].astype(np.float32))

    # -------------------------
    # scheduler
    # -------------------------
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min",
        factor=float(scheduler_factor),
        patience=int(scheduler_patience),
        min_lr=float(lr_min),
    )

    # train 데이터는 GPU에 한 번만 올림 (매 epoch 복사하지 않음)
    x_train_dev = x_train.to(device, non_blocking=True)
    y_train_dev = y_train.to(device, non_blocking=True)

    # -------------------------
    # early stop configs
    # -------------------------
    stopper = TerminateOnLowLossTorch(target_loss=earlystop_train_loss)

    best_val = float("inf")
    best_train = float("inf")
    best_test = None
    best_epoch = None
    best_state = None
    epochs_ran = 0
    stopped_reason = "max_epochs"

    # min-lr stall trackers
    minlr_stall = 0

    # CSV
    loss_csv = None
    if save_csv:
        loss_csv = loss_dir / f"Loss_Profile_{Data_Type}_{k}_11{tag}.csv"
        with open(loss_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "loss", "val_loss", "lr", "time_s"])

    # -------------------------
    # training loop
    # -------------------------
    total_t0 = time.perf_counter()

    for ep in range(start_epoch, int(epochs) + 1):
        # -------------------------
        # training prep
        # -------------------------
        ep_t0 = time.perf_counter()
        
        # model: "train mode"
        model.train()

        # dataloader-like batching
        num_train = x_train.shape[0]
        steps = int(math.ceil(num_train / float(batch_size)))
        # loss 합은 GPU에 모았다가 epoch 끝에 한 번만 CPU로 꺼냄 (step마다 동기화하지 않음)
        epoch_loss_sum = torch.zeros((), device=device, dtype=torch.float64)

        amp_ctx = autocast("cuda") if (use_amp and device.type == "cuda") else nullcontext()

        for si in range(steps):
            s = si * batch_size
            e = min(num_train, (si + 1) * batch_size)
            xb = x_train_dev[s:e]
            yb = y_train_dev[s:e]

            if optimizer_name == "sam":
                loss = sam_step(optimizer, scaler, lambda: _batch_mae(model, xb, yb, amp_ctx), sam_rho)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss = _batch_mae(model, xb, yb, amp_ctx)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            epoch_loss_sum += loss.detach().double() * (e - s)

        epoch_loss = float(epoch_loss_sum.item()) / float(num_train)

        # -------------------------
        # validation
        # -------------------------
        val_loss = _eval_mae(model, x_val, y_val, device)

        # scheduler step (val 기반)
        scheduler.step(val_loss)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        # best tracking (val)
        if val_loss + save_min_delta < best_val:
            best_val = float(val_loss)
            best_train = float(epoch_loss)
            best_epoch = ep
            if test_mode == "on_improvement":
                best_test = _eval_mae(model, x_test, y_test, device)
            if test_mode == "at_end" or best_weights_path is not None:
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

        # save check point
            if save_ckpt:
                try:
                    full_obj = {
                        "model": _to_cpu_state_dict(model.state_dict()),
                        "optimizer": optimizer.state_dict(),
                        "scaler": (scaler.state_dict() if scaler.is_enabled() else None),
                        "epoch": int(ep),
                        "base_lr": float(base_lr),
                        "Data_Type": str(Data_Type),
                        "k": int(k),
                        "reason": "best_val",
                    }
                    torch.save(full_obj, best_full_ckpt)
                except Exception as e:
                    print(f"⚠️ BEST_FULL save failed: {e}")

        # loss write
        dt = time.perf_counter() - ep_t0
        if loss_csv is not None:
            with open(loss_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([int(ep), float(epoch_loss), float(val_loss), float(cur_lr), float(dt)])

        # print
        if ep == start_epoch or ep == epochs or ep % log_every == 0:
            print(f"Epoch {ep:03d}/{int(epochs)} | lr={cur_lr:.2e} | loss={epoch_loss:.6f} | val_loss={val_loss:.6f} | {dt:.2f}s")


        if stopper is not None and stopper.should_stop(epoch_loss):
            stopped_reason = "train_loss_reached"
            print(f"✅ Target train loss reached: {epoch_loss:.6f} -> stop")

            epochs_ran = int(ep)
            break

        # min lr stall stop (OFF면 patience=0)
        if stop_on_min_lr_patience and (stop_on_min_lr_patience > 0):
            if cur_lr <= float(lr_min) + 1e-30:
                minlr_stall += 1
            else:
                minlr_stall = 0

            if minlr_stall >= int(stop_on_min_lr_patience):
                stopped_reason = f"min_lr_stall_{int(stop_on_min_lr_patience)}"
                epochs_ran = int(ep)
                print(f"⛔ Stop: {stopped_reason}")
                break

        epochs_ran = int(ep)

    total_time_s = time.perf_counter() - total_t0
    if best_state is not None and test_mode == "at_end":
        model.load_state_dict(best_state)
        best_test = _eval_mae(model, x_test, y_test, device)

    if best_state is not None and best_weights_path is not None:
        weights_path = Path(best_weights_path)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = weights_path.with_suffix(weights_path.suffix + ".tmp")
        torch.save({
            "model": _to_cpu_state_dict(best_state),
            "epoch": best_epoch,
            "best_val_mae": best_val,
            "model_config": {
                "num_layers": num_layers,
                "num_neurons": num_neurons,
                "dropout_rate": dropout_rate,
            },
        }, temporary_path)
        temporary_path.replace(weights_path)

    ret = {
        "k": int(k),
        "best_train": float(best_train),
        "best_val": float(best_val),
        "best_test": (float(best_test) if best_test is not None else None),
        "best_epoch": best_epoch,
        "epochs_ran": int(epochs_ran),
        "stop_reason": str(stopped_reason),

        # "best_ckpt_path": str(best_ckpt),
        "best_ckpt_full_path": str(best_full_ckpt),

        "csv_path": (str(loss_csv) if loss_csv is not None else None),
        "total_time_s": float(total_time_s),
    }


    if resume_meta:
        ret["resume_meta"] = resume_meta

    return ret
