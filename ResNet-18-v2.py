from __future__ import annotations

import csv
import glob as _glob
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

_hits = _glob.glob("/kaggle/input/**/train.npz", recursive=True)
if not _hits:
    raise FileNotFoundError("train.npz not found anywhere under /kaggle/input")
DATA_DIR = Path(_hits[0]).parent
OUT = Path("/kaggle/working/submission.csv")

SEED = 0
EPOCHS = 60
BATCH = 128
LR = 1e-3
NUM_CLASSES = 8
N_FOLDS = 5


def set_seed(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def compute_mean_std(imgs: np.ndarray) -> tuple[tuple, tuple]:
    x = imgs.astype(np.float32) / 255.0  # (N,28,28,3)
    mean = tuple(x.mean(axis=(0, 1, 2)).tolist())
    std = tuple((x.std(axis=(0, 1, 2)) + 1e-6).tolist())
    return mean, std


def train_tf(mean, std) -> T.Compose:
    return T.Compose([
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomRotation(20),
        T.RandomCrop(28, padding=3, padding_mode="reflect"),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def test_tf(mean, std) -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(mean, std)])


class ArrDS(Dataset):
    """Images + targets. For the test set, targets carry the ids."""

    def __init__(self, imgs, targets, tf):
        self.imgs, self.targets, self.tf = imgs, targets.reshape(-1), tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.imgs[i])), int(self.targets[i])


def resnet18_small(num_classes: int) -> nn.Module:
    m = tvm.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class EMA:
    """Exponential moving average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


def _orient(x: torch.Tensor, k: int) -> torch.Tensor:
    rot = torch.rot90(x, k % 4, dims=[2, 3])
    return torch.flip(rot, dims=[3]) if k >= 4 else rot


@torch.no_grad()
def tta_softmax(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    probs = 0.0
    for k in range(8):
        probs = probs + F.softmax(model(_orient(x, k)), dim=1)
    return probs / 8.0


def make_folds(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Stratified fold id per sample."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    print("device:", device, "| amp:", use_amp, "| data:", DATA_DIR)

    train = np.load(DATA_DIR / "train.npz")
    X = np.asarray(train["images"]).astype(np.uint8)
    y = np.asarray(train["labels"]).reshape(-1)
    test = np.load(DATA_DIR / "test.npz")
    Xte = np.asarray(test["images"]).astype(np.uint8)
    test_ids = np.asarray(test["ids"]).reshape(-1)

    mean, std = compute_mean_std(X)
    print("mean:", [round(m, 3) for m in mean], "std:", [round(s, 3) for s in std])

    # class weights for the imbalanced classes
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1.0))
    class_w = torch.tensor(weights, dtype=torch.float32, device=device)

    fold = make_folds(y, N_FOLDS, SEED)
    te_ds = ArrDS(Xte, test_ids, test_tf(mean, std))
    te = DataLoader(te_ds, BATCH, shuffle=False, num_workers=2,
                    pin_memory=torch.cuda.is_available())

    test_probs = np.zeros((len(Xte), NUM_CLASSES), dtype=np.float32)
    oof_acc = []

    for f in range(N_FOLDS):
        print(f"\n===== fold {f+1}/{N_FOLDS} =====")
        tr_mask = fold != f
        va_mask = ~tr_mask
        tr_ds = ArrDS(X[tr_mask], y[tr_mask], train_tf(mean, std))
        va_ds = ArrDS(X[va_mask], y[va_mask], test_tf(mean, std))
        pin = torch.cuda.is_available()
        tr = DataLoader(tr_ds, BATCH, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
        va = DataLoader(va_ds, BATCH, shuffle=False, num_workers=2, pin_memory=pin)

        model = resnet18_small(NUM_CLASSES).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)
        warmup = 3
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - warmup)
        loss_fn = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        ema = EMA(model, decay=0.999)

        for epoch in range(EPOCHS):
            model.train()
            if epoch < warmup:
                for g in opt.param_groups:
                    g["lr"] = LR * (epoch + 1) / warmup
            for x, t in tr:
                x, t = x.to(device), t.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = loss_fn(model(x), t)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                ema.update(model)
            if epoch >= warmup:
                sched.step()

            # validate with EMA weights
            eval_model = resnet18_small(NUM_CLASSES).to(device)
            ema.copy_to(eval_model)
            eval_model.eval()
            correct = tot = 0
            with torch.no_grad():
                for x, t in va:
                    x, t = x.to(device), t.to(device)
                    correct += int((eval_model(x).argmax(1) == t).sum())
                    tot += len(t)
            acc = correct / max(1, tot)
            if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
                print(f"  epoch {epoch+1}/{EPOCHS} val_acc={acc:.4f}")

        oof_acc.append(acc)

        eval_model.eval()
        start = 0
        with torch.no_grad():
            for x, _ in te:
                x = x.to(device)
                p = tta_softmax(eval_model, x).cpu().numpy()
                test_probs[start:start + len(p)] += p
                start += len(p)

    print("\nper-fold val_acc:", [round(a, 4) for a in oof_acc],
          "| mean:", round(float(np.mean(oof_acc)), 4))

    test_probs /= N_FOLDS
    preds = test_probs.argmax(axis=1)

    rows = sorted(zip(test_ids.tolist(), preds.tolist()), key=lambda r: r[0])
    with OUT.open("w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["id", "label"])
        w.writerows(rows)
    print("wrote", OUT, "rows:", len(rows))


if __name__ == "__main__":
    main()
