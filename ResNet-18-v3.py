"""Kaggle BloodMNIST — ResNet-18 v3: ImageNet-pretrained, upscaled to 128px.

Competition: https://www.kaggle.com/competitions/proba-hama
Output: /kaggle/working/submission.csv with columns id,label.

What changed over v2 (in order of expected gain):
  1. ImageNet-pretrained ResNet-18 with its ORIGINAL stem (7x7 conv + maxpool),
     images upscaled 28 -> 128 px so the pretrained filters see cell-sized detail.
  2. All augmentation + resizing runs on the GPU in one batched op
     (random rotation 0-360, flip, small scale/shift, light color jitter),
     so the CPU data loader is no longer the bottleneck at 128 px.
  3. No class weights: the score is plain accuracy, and class weights trade
     accuracy on the common classes for recall on the rare ones.
  4. 5-fold CV, EMA weights, best epoch per fold, 8-way TTA on softmax,
     softmax-average of the 5 fold models.
  5. Per-fold test probabilities are saved (.npy) so they can be ensembled
     later with other models, and a finished fold is skipped on re-run.

Kaggle setup: Accelerator = GPU, and Settings -> Internet = ON
(needed once to download the ImageNet weights).
"""
from __future__ import annotations

import copy
import csv
import glob
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

# ---------------- config ----------------
SEED = 0
IMG = 128            # upscaled input size (112-160 is the sweet spot)
EPOCHS = 25
BATCH = 128
LR = 1e-3
WD = 0.05
N_FOLDS = 5
NUM_CLASSES = 8
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.998
FOLDS_TO_RUN = None  # e.g. [0] to try one fold quickly; None = all folds

# ---------------- paths ----------------
_hits = glob.glob("/kaggle/input/**/train.npz", recursive=True)
if not _hits:
    raise FileNotFoundError("train.npz not found anywhere under /kaggle/input")
DATA_DIR = Path(_hits[0]).parent
WORK = Path("/kaggle/working")
OUT = WORK / "submission.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def set_seed(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


# ---------------- GPU preprocessing ----------------
def _to_float(xu8: torch.Tensor) -> torch.Tensor:
    """(B,28,28,3) uint8 -> (B,3,28,28) float in [0,1]."""
    return xu8.permute(0, 3, 1, 2).float().div_(255.0)


def _finish(x: torch.Tensor) -> torch.Tensor:
    x = (x - MEAN) / STD
    return x.contiguous(memory_format=torch.channels_last)


def prep_eval(xu8: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(_to_float(xu8), size=(IMG, IMG), mode="bilinear", align_corners=False)
    return _finish(x)


def prep_train(xu8: torch.Tensor) -> torch.Tensor:
    x = _to_float(xu8)
    b = x.shape[0]
    # light color jitter (at 28 px, cheap)
    bright = torch.empty(b, 1, 1, 1, device=device).uniform_(0.9, 1.1)
    contr = torch.empty(b, 1, 1, 1, device=device).uniform_(0.9, 1.1)
    satur = torch.empty(b, 1, 1, 1, device=device).uniform_(0.9, 1.1)
    x = x * bright
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * contr + m
    g = x.mean(dim=1, keepdim=True)
    x = (g + (x - g) * satur).clamp_(0.0, 1.0)
    # rotation 0-360 + flip + scale + shift, resized to IMG in ONE grid_sample
    ang = torch.empty(b, device=device).uniform_(0, 2 * math.pi)
    scale = torch.empty(b, device=device).uniform_(0.9, 1.1)
    flip = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    shift = 3.0 * 2.0 / 28.0  # +-3 px in normalized coords
    tx = torch.empty(b, device=device).uniform_(-shift, shift)
    ty = torch.empty(b, device=device).uniform_(-shift, shift)
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([
        torch.stack([cos * flip, -sin, tx], dim=1),
        torch.stack([sin * flip, cos, ty], dim=1),
    ], dim=1)  # (B,2,3)
    grid = F.affine_grid(theta, size=(b, 3, IMG, IMG), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return _finish(x)


# ---------------- model ----------------
def build_model() -> nn.Module:
    try:
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        pre = True
    except Exception as e:  # no internet -> still runs, but expect lower accuracy
        print("!!! WARNING: could not load ImageNet weights (turn Internet ON):", e)
        m = tvm.resnet18(weights=None)
        pre = False
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    build_model.pretrained = pre
    return m.to(device, memory_format=torch.channels_last)


class EMA:
    """Exponential moving average of weights (incl. BatchNorm buffers)."""

    def __init__(self, model: nn.Module, decay: float):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.n = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def _orient(x: torch.Tensor, k: int) -> torch.Tensor:
    r = torch.rot90(x, k % 4, dims=(2, 3))
    return torch.flip(r, dims=(3,)) if k >= 4 else r


@torch.no_grad()
def predict_probs(model: nn.Module, xu8: torch.Tensor, tta: bool) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(xu8), 256):
        x = prep_eval(xu8[i:i + 256])
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            if tta:
                p = sum(F.softmax(model(_orient(x, k)).float(), dim=1) for k in range(8)) / 8.0
            else:
                p = F.softmax(model(x).float(), dim=1)
        out.append(p.cpu())
    return torch.cat(out).numpy()


def make_folds(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


# ---------------- one fold ----------------
def train_fold(f: int, Xg: torch.Tensor, yg: torch.Tensor, tr_idx: np.ndarray, va_idx: np.ndarray):
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps_per_epoch = len(tr_idx) // BATCH
    total = EPOCHS * steps_per_epoch
    warm = steps_per_epoch  # 1 epoch warmup

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    ema = EMA(model, EMA_DECAY)

    tr_t = torch.from_numpy(tr_idx).to(device)
    va_t = torch.from_numpy(va_idx).to(device)
    y_va = yg[va_t].cpu().numpy()
    best_acc, best_state, best_ep = -1.0, None, -1

    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        run_loss = 0.0
        for s in range(steps_per_epoch):
            bi = perm[s * BATCH:(s + 1) * BATCH]
            x = prep_train(Xg[bi])
            t = yg[bi]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                loss = loss_fn(model(x), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            run_loss += float(loss)
        p = predict_probs(ema.m, Xg[va_t], tta=False)
        acc = float((p.argmax(1) == y_va).mean())
        if acc > best_acc:
            best_acc, best_ep = acc, ep + 1
            best_state = {k: v.detach().clone() for k, v in ema.m.state_dict().items()}
        print(f"  fold {f+1} ep {ep+1:2d}/{EPOCHS} loss={run_loss/steps_per_epoch:.4f} "
              f"val_acc(ema)={acc:.4f} best={best_acc:.4f}@{best_ep} ({time.time()-t0:.0f}s)")

    ema.m.load_state_dict(best_state)
    return ema.m


# ---------------- main ----------------
def main() -> None:
    set_seed(SEED)
    print("device:", device, "| amp:", USE_AMP, "| img:", IMG, "| data:", DATA_DIR)

    tr = np.load(DATA_DIR / "train.npz")
    X = np.asarray(tr["images"]).astype(np.uint8)
    y = np.asarray(tr["labels"]).reshape(-1).astype(np.int64)
    te = np.load(DATA_DIR / "test.npz")
    Xte = np.asarray(te["images"]).astype(np.uint8)
    test_ids = np.asarray(te["ids"]).reshape(-1)
    print("train:", X.shape, "test:", Xte.shape, "class counts:", np.bincount(y, minlength=NUM_CLASSES).tolist())

    Xg = torch.from_numpy(X).to(device)
    yg = torch.from_numpy(y).to(device)
    Xte_g = torch.from_numpy(Xte).to(device)

    fold = make_folds(y, N_FOLDS, SEED)
    folds = range(N_FOLDS) if FOLDS_TO_RUN is None else FOLDS_TO_RUN
    oof = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    test_probs, done = [], []

    for f in folds:
        tp_path = WORK / f"v3_test_probs_fold{f}.npy"
        oof_path = WORK / f"v3_oof_probs_fold{f}.npy"
        va_idx = np.where(fold == f)[0]
        tr_idx = np.where(fold != f)[0]
        if tp_path.is_file() and oof_path.is_file():
            print(f"fold {f+1}: found saved probs, skipping")
            oof[va_idx] = np.load(oof_path)
            test_probs.append(np.load(tp_path))
            done.append(f)
            continue
        print(f"\n===== fold {f+1}/{N_FOLDS} | train {len(tr_idx)} | val {len(va_idx)} =====")
        model = train_fold(f, Xg, yg, tr_idx, va_idx)
        p_va = predict_probs(model, Xg[torch.from_numpy(va_idx).to(device)], tta=True)
        acc_tta = float((p_va.argmax(1) == y[va_idx]).mean())
        print(f"fold {f+1} val_acc with 8x TTA: {acc_tta:.4f}")
        p_te = predict_probs(model, Xte_g, tta=True)
        np.save(oof_path, p_va)
        np.save(tp_path, p_te)
        oof[va_idx] = p_va
        test_probs.append(p_te)
        done.append(f)
        del model
        torch.cuda.empty_cache()

    mask = np.isin(fold, done)
    cv = float((oof[mask].argmax(1) == y[mask]).mean())
    print(f"\nCV accuracy (out-of-fold, TTA) over folds {[d+1 for d in done]}: {cv:.4f}")
    print("pretrained weights used:", getattr(build_model, "pretrained", "?"))

    probs = np.mean(test_probs, axis=0)
    np.save(WORK / "v3_test_probs_mean.npy", probs)
    preds = probs.argmax(1)
    rows = sorted(zip(test_ids.tolist(), preds.tolist()), key=lambda r: r[0])
    with OUT.open("w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["id", "label"])
        w.writerows(rows)
    print("wrote", OUT, "rows:", len(rows), "| pred counts:", np.bincount(preds, minlength=NUM_CLASSES).tolist())


if __name__ == "__main__":
    main()
