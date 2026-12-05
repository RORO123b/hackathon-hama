from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

import glob as _glob

_hits = _glob.glob("/kaggle/input/**/train.npz", recursive=True)
if not _hits:
    raise FileNotFoundError("train.npz not found anywhere under /kaggle/input")
DATA_DIR = Path(_hits[0]).parent
OUT = Path("/kaggle/working/submission.csv")

SEED = 0
EPOCHS = 30
BATCH = 128
LR = 1e-3
NUM_CLASSES = 8


def set_seed(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def train_tf() -> T.Compose:
    return T.Compose([T.RandomHorizontalFlip(0.5), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])


def test_tf() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])


class ArrDS(Dataset):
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


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| data:", DATA_DIR)

    train = np.load(DATA_DIR / "train.npz")
    X, y = np.asarray(train["images"]).astype(np.uint8), np.asarray(train["labels"]).reshape(-1)
    test = np.load(DATA_DIR / "test.npz")
    Xte = np.asarray(test["images"]).astype(np.uint8)
    test_ids = np.asarray(test["ids"]).reshape(-1)

    # stratified 10% validation split
    rng = np.random.default_rng(SEED)
    val_mask = np.zeros(len(X), dtype=bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val_mask[idx[: max(1, round(len(idx) * 0.1))]] = True
    tr_ds = ArrDS(X[~val_mask], y[~val_mask], train_tf())
    va_ds = ArrDS(X[val_mask], y[val_mask], test_tf())
    te_ds = ArrDS(Xte, test_ids, test_tf())  # targets carry the ids here

    pin = torch.cuda.is_available()
    tr = DataLoader(tr_ds, BATCH, shuffle=True, num_workers=2, pin_memory=pin)
    va = DataLoader(va_ds, BATCH, shuffle=False, num_workers=2, pin_memory=pin)
    te = DataLoader(te_ds, BATCH, shuffle=False, num_workers=2, pin_memory=pin)

    model = resnet18_small(NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc, best_state = 0.0, None
    for epoch in range(EPOCHS):
        model.train()
        for x, t in tr:
            x, t = x.to(device), t.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        correct = tot = 0
        with torch.no_grad():
            for x, t in va:
                x, t = x.to(device), t.to(device)
                correct += int((model(x).argmax(1) == t).sum())
                tot += len(t)
        acc = correct / max(1, tot)
        print(f"epoch {epoch+1}/{EPOCHS} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("best val_acc:", round(best_acc, 4))

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    rows = []
    with torch.no_grad():
        for x, ids in te:
            x = x.to(device)
            logits = model(x) + model(torch.flip(x, dims=[3]))  # flip TTA
            preds = logits.argmax(1).cpu().tolist()
            rows.extend(zip(ids.tolist(), preds))
    rows.sort(key=lambda r: r[0])

    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows(rows)
    print("wrote", OUT, "rows:", len(rows))


if __name__ == "__main__":
    main()
