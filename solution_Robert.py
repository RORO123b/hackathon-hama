#!/usr/bin/env python
"""
Hackathon ML - BloodMNIST (28x28 RGB, 8 clase)

Abordare (descriere pentru predare):
  1. Validare: StratifiedKFold (5 fold-uri) pe train.npz; pastram predictiile out-of-fold (OOF).
  2. Modele: CNN-uri preantrenate (ResNet50, ConvNeXt-tiny, EfficientNet-B0) fine-tunate complet
     pe imagini marite (96 px) + un CNN mic antrenat de la zero pe 28 px, pentru diversitate.
  3. Augmentari pe GPU: grupul dihedral (flip/rotatii de 90 grade, celulele nu au orientare),
     variatii mici de luminozitate/contrast/culoare. Label smoothing 0.1, AdamW, OneCycle, AMP.
  4. Inferenta: TTA cu cele 8 transformari dihedrale; testul = media modelelor din fold-uri.
  5. Ansamblu: media probabilitatilor tuturor modelelor vs. stacking (regresie logistica pe OOF);
     submission.csv = varianta mai buna pe CV. Nu ne luam dupa leaderboard-ul public.

Rulare (Kaggle Notebook cu GPU, Internet ON pentru greutatile preantrenate):
    python solution.py                      # toate modelele, 5 fold-uri
    python solution.py --models resnet50_96 # doar un model (fiecare coleg poate rula altul)
    python solution.py --ensemble-only      # doar combina fisierele .npy existente

Fiecare model salveaza oof_<nume>.npy si test_<nume>.npy in --out, deci membrii echipei pot
rula modele diferite si apoi pot copia fisierele intr-un singur folder pentru ansamblu
(IMPORTANT: acelasi --seed si acelasi --folds la toti, ca sa fie aceleasi fold-uri).
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

NUM_CLASSES = 8
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CONFIGS = {
    # nume: arhitectura (timm), rezolutie, lr maxim, weight decay, epoci, batch size
    "resnet50_96": dict(arch="resnet50", size=96, lr=3e-4, wd=1e-2, epochs=25, bs=128),
    "convnext_tiny_96": dict(arch="convnext_tiny", size=96, lr=2e-4, wd=5e-2, epochs=25, bs=128),
    "effnet_b0_96": dict(arch="efficientnet_b0", size=96, lr=1e-3, wd=1e-2, epochs=30, bs=128),
    "smallcnn_28": dict(arch="smallcnn", size=28, lr=2e-3, wd=5e-2, epochs=60, bs=256),
    # varianta usoara, utila pe CPU / pentru teste rapide
    "tinycnn_28": dict(arch="smallcnn", width=24, size=28, lr=3e-3, wd=5e-2, epochs=30, bs=128),
    "resnet18_64": dict(arch="resnet18", size=64, lr=5e-4, wd=1e-2, epochs=25, bs=128),
    # rezolutie mai mare: mai lente (~2-3x), dar de obicei mai precise
    "convnext_tiny_160": dict(arch="convnext_tiny", size=160, lr=2e-4, wd=5e-2, epochs=25, bs=96),
    "convnext_small_128": dict(arch="convnext_small", size=128, lr=1.5e-4, wd=5e-2, epochs=25, bs=96),
    "effnet_b2_160": dict(arch="efficientnet_b2", size=160, lr=1e-3, wd=1e-2, epochs=30, bs=96),
}
DEFAULT_MODELS = ["resnet50_96", "convnext_tiny_96", "effnet_b0_96", "smallcnn_28"]


# ----------------------------------------------------------------------------- utilitare
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_split(d, split):
    """Incarca <split>.npz sau folderul dezarhivat <split>/{images,labels,ids}.npy."""
    npz = os.path.join(d, f"{split}.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        return {k: z[k] for k in z.files}
    folder = os.path.join(d, split)
    if os.path.exists(os.path.join(folder, "images.npy")):
        return {f[:-4]: np.load(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".npy")}
    return None


def load_data(user_dir):
    candidates = [user_dir] if user_dir else []
    candidates += ["/kaggle/input/proba-hama", "/kaggle/input/competitions/proba-hama",
                   "proba-hama", ".", "data"]
    if os.path.isdir("/kaggle/input"):  # orice alt folder montat pe Kaggle
        for root, _, files in os.walk("/kaggle/input"):
            if "train.npz" in files or (os.path.basename(root) == "train" and "images.npy" in files):
                candidates.append(root if "train.npz" in files else os.path.dirname(root))
    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        tr, te = _load_split(d, "train"), _load_split(d, "test")
        if tr is not None and te is not None:
            print("date din:", os.path.abspath(d))
            return d, tr, te
    raise FileNotFoundError("Nu gasesc train.npz/test.npz. Foloseste --data /cale/catre/folder")


def check_submission(path, test_ids, data_dir):
    """Aceleasi verificari ca la Kaggle: antet, nr. linii, id-uri, etichete 0..7."""
    s = pd.read_csv(path)
    assert list(s.columns) == ["id", "label"], s.columns
    assert len(s) == len(test_ids), (len(s), len(test_ids))
    assert set(s["id"]) == set(np.asarray(test_ids).tolist()), "id-uri diferite de test"
    assert s["id"].is_unique and s["label"].between(0, 7).all()
    sample = os.path.join(data_dir, "sample_submission.csv")
    if os.path.exists(sample):
        assert set(pd.read_csv(sample)["id"]) == set(s["id"]), "id-uri diferite de sample_submission"
    print(f"  OK: {path} ({len(s)} linii, distributie {np.bincount(s['label'], minlength=8)})")


class SmallCNN(nn.Module):
    """CNN mic pentru 28x28, fara downsampling agresiv la inceput."""

    def __init__(self, n_classes=NUM_CLASSES, width=64):
        super().__init__()
        w = width

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, w), nn.MaxPool2d(2),          # 14
            block(w, 2 * w), nn.MaxPool2d(2),      # 7
            block(2 * w, 4 * w), nn.MaxPool2d(2),  # 3
            block(4 * w, 4 * w),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(4 * w, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def make_model(arch, pretrained, width=64):
    if arch == "smallcnn":
        return SmallCNN(width=width)
    import timm
    try:
        return timm.create_model(arch, pretrained=pretrained, num_classes=NUM_CLASSES)
    except Exception as e:  # fara internet -> nu putem descarca greutatile
        print(f"[WARN] nu pot incarca greutati preantrenate pentru {arch} ({e}); pornesc de la zero")
        return timm.create_model(arch, pretrained=False, num_classes=NUM_CLASSES)


# ----------------------------------------------------------------------------- date pe GPU
def dihedral(x, k):
    """Transformare dihedrala deterministica k in 0..7 (pentru TTA)."""
    if k & 1:
        x = x.flip(3)
    if k & 2:
        x = x.flip(2)
    if k & 4:
        x = x.transpose(2, 3)
    return x


def random_dihedral(x):
    """Transformare dihedrala aleatoare, independenta pe fiecare imagine din batch."""
    b = x.shape[0]
    for op in (lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.transpose(2, 3)):
        m = torch.rand(b, device=x.device) < 0.5
        x = torch.where(m.view(b, 1, 1, 1), op(x), x)
    return x


def color_jitter(x):
    b = x.shape[0]
    dev = x.device
    bright = 1 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.3
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.3
    gain = 1 + (torch.rand(b, 3, 1, 1, device=dev) - 0.5) * 0.1
    x = x * bright * gain
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * contrast + m).clamp(0, 1)


def prep(xb_uint8, size, train, mean, std):
    x = xb_uint8.float() / 255.0
    if train:
        x = random_dihedral(x)
        x = color_jitter(x)
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - mean) / std


@torch.no_grad()
def predict(model, X, size, dev, mean, std, tta=True, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        ks = range(8) if tta else [0]
        p = 0
        for k in ks:
            x = prep(dihedral(xb, k), size, False, mean, std)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                logits = model(x)
            p = p + logits.float().softmax(1)
        out.append((p / len(ks)).cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- antrenare
def train_fold(cfg, X, y, tr_idx, va_idx, Xte, dev, seed, pretrained, epochs, mean, std,
               pseudo=None):
    set_seed(seed)
    model = make_model(cfg["arch"], pretrained, cfg.get("width", 64)).to(dev)
    bs, size = cfg["bs"], cfg["size"]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    if pseudo is not None:  # imagini de test sigure, cu eticheta prezisa de ansamblu
        Xtr, ytr = torch.cat([Xtr, pseudo[0]]), torch.cat([ytr, pseudo[1]])
    Xva, yva = X[va_idx], y[va_idx]
    n = len(Xtr)
    bs = min(bs, n)
    spe = n // bs  # drop_last
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * spe,
                                                pct_start=0.15)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        total = 0.0
        for i in range(spe):
            idx = perm[i * bs:(i + 1) * bs]
            xb = prep(Xtr[idx], size, True, mean, std)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                loss = crit(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        if ep % 5 == 4 or ep == epochs - 1:
            acc = (predict(model, Xva, size, dev, mean, std, tta=False).argmax(1)
                   == yva.cpu().numpy()).mean()
            print(f"    ep {ep + 1:3d}/{epochs}  loss {total / spe:.4f}  val acc {acc:.4f}", flush=True)

    # folosim ultima epoca (nu alegem cea mai buna pe validare -> OOF ramane nepartinitor)
    p_va = predict(model, Xva, size, dev, mean, std, tta=True)
    p_te = predict(model, Xte, size, dev, mean, std, tta=True)
    return p_va, p_te


def run_model(name, X, y_np, y, Xte, args, dev, mean, std):
    cfg = CONFIGS[name]
    if args.seed != 42:  # alt seed = alt model in ansamblu, cu fisiere separate
        name = f"{name}_s{args.seed}"
    pseudo = None
    if args.pseudo:
        # pseudo-etichete: media tuturor test_*.npy existente; pastram doar predictiile sigure
        files = sorted(f for f in os.listdir(args.out) if f.startswith("test_") and f.endswith(".npy"))
        if not files:
            raise RuntimeError("--pseudo are nevoie de test_*.npy in --out")
        p = np.mean([np.load(os.path.join(args.out, f)) for f in files], axis=0)
        keep = p.max(1) >= args.pseudo_thr
        print(f"[{name}] pseudo-etichete din {len(files)} modele: {keep.sum()}/{len(p)} imagini de test "
              f"(prag {args.pseudo_thr})")
        pseudo = (Xte[torch.as_tensor(np.where(keep)[0], device=dev)],
                  torch.as_tensor(p.argmax(1)[keep], device=dev))
        name = f"{name}_pl"
    oof_path = os.path.join(args.out, f"oof_{name}.npy")
    te_path = os.path.join(args.out, f"test_{name}.npy")
    if os.path.exists(oof_path) and os.path.exists(te_path) and not args.force:
        print(f"[{name}] gasit pe disc, sar peste antrenare")
        return
    epochs = args.epochs or cfg["epochs"]
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    test = np.zeros((len(Xte), NUM_CLASSES), dtype=np.float32)
    t0 = time.time()
    for f, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_np)), y_np)):
        ck = os.path.join(args.out, f"fold_{name}_{f}of{args.folds}.npz")  # checkpoint per fold
        if os.path.exists(ck) and not args.force:
            z = np.load(ck)
            p_va, p_te = z["p_va"], z["p_te"]
            print(f"[{name}] fold {f + 1}/{args.folds} gasit pe disc, sar peste")
        else:
            print(f"[{name}] fold {f + 1}/{args.folds}", flush=True)
            tr_t = torch.as_tensor(tr_idx, device=dev)
            va_t = torch.as_tensor(va_idx, device=dev)
            p_va, p_te = train_fold(cfg, X, y, tr_t, va_t, Xte, dev, args.seed + f,
                                    bool(args.pretrained), epochs, mean, std, pseudo)
            np.savez(ck, p_va=p_va, p_te=p_te)
        oof[va_idx] = p_va
        test += p_te / args.folds
        print(f"[{name}] fold {f + 1} acc (TTA): {(p_va.argmax(1) == y_np[va_idx]).mean():.4f}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"[{name}] OOF acc: {(oof.argmax(1) == y_np).mean():.4f}")
    np.save(oof_path, oof)
    np.save(te_path, test)


# ----------------------------------------------------------------------------- ansamblu
def ensemble(args, y_np, test_ids, data_dir):
    names = sorted(f[4:-4] for f in os.listdir(args.out) if f.startswith("oof_") and f.endswith(".npy")
                   and os.path.exists(os.path.join(args.out, f"test_{f[4:-4]}.npy")))
    if not names:
        raise RuntimeError("Nu exista predictii salvate (oof_*.npy / test_*.npy)")
    oofs = {n: np.load(os.path.join(args.out, f"oof_{n}.npy")) for n in names}
    tests = {n: np.load(os.path.join(args.out, f"test_{n}.npy")) for n in names}
    print("\n=== Acuratete OOF per model ===")
    for n in names:
        print(f"  {n:22s} {(oofs[n].argmax(1) == y_np).mean():.4f}")

    # 1) media simpla
    oof_mean = np.mean([oofs[n] for n in names], axis=0)
    test_mean = np.mean([tests[n] for n in names], axis=0)
    acc_mean = (oof_mean.argmax(1) == y_np).mean()
    print(f"  {'ANSAMBLU (medie)':22s} {acc_mean:.4f}")

    # 2) stacking: regresie logistica pe log-probabilitati, evaluata prin CV pe OOF
    feats_oof = np.concatenate([np.log(oofs[n] + 1e-6) for n in names], axis=1)
    feats_te = np.concatenate([np.log(tests[n] + 1e-6) for n in names], axis=1)
    lr = LogisticRegression(C=0.5, max_iter=2000)
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed + 123)
    stack_pred = cross_val_predict(lr, feats_oof, y_np, cv=cv, method="predict_proba")
    acc_stack = (stack_pred.argmax(1) == y_np).mean()
    print(f"  {'ANSAMBLU (stacking)':22s} {acc_stack:.4f}")
    lr.fit(feats_oof, y_np)
    test_stack = lr.predict_proba(feats_te)

    def save(path, probs):
        pd.DataFrame({"id": test_ids, "label": probs.argmax(1).astype(int)}).to_csv(path, index=False)

    save(os.path.join(args.out, "submission_mean.csv"), test_mean)
    save(os.path.join(args.out, "submission_stack.csv"), test_stack)
    best = test_stack if acc_stack > acc_mean + 1e-9 else test_mean
    save(os.path.join(args.out, "submission.csv"), best)
    for n in names:  # cate un fisier pentru fiecare model, ca sa le poti compara pe Kaggle
        save(os.path.join(args.out, f"submission_{n}.csv"), tests[n])
        if not args.limit:
            check_submission(os.path.join(args.out, f"submission_{n}.csv"), test_ids, data_dir)
    if not args.limit:
        for f in ("submission.csv", "submission_mean.csv", "submission_stack.csv"):
            check_submission(os.path.join(args.out, f), test_ids, data_dir)
    print(f"\nScris: submission.csv ({'stacking' if best is test_stack else 'medie'}), "
          f"submission_mean.csv, submission_stack.csv in {args.out}")
    print("Sugestie pentru cele 2 fisiere finale pe Kaggle: submission_mean.csv si submission_stack.csv")

    # matricea de confuzie pe OOF (unde gresim)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_np, oof_mean.argmax(1))
    print("\nMatricea de confuzie (OOF, medie):\n", cm)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder cu train.npz / test.npz")
    ap.add_argument("--out", default="/kaggle/working" if os.path.exists("/kaggle/working") else "outputs")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(CONFIGS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=0, help="suprascrie nr. de epoci (0 = din config)")
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="reantreneaza chiar daca exista fisiere")
    ap.add_argument("--ensemble-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="doar primele N imagini (test rapid)")
    ap.add_argument("--pseudo", action="store_true",
                    help="adauga la train imaginile de test sigure, etichetate de ansamblul existent")
    ap.add_argument("--pseudo-thr", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d, train, test = load_data(args.data)
    X_np, y_np = train["images"], train["labels"].ravel().astype(np.int64)
    Xte_np, test_ids = test["images"], test["ids"].ravel()
    if args.limit:
        X_np, y_np = X_np[:args.limit], y_np[:args.limit]
        Xte_np, test_ids = Xte_np[:args.limit], test_ids[:args.limit]
    print(f"train {X_np.shape}, test {Xte_np.shape}, distributie clase: {np.bincount(y_np, minlength=8)}")

    if not args.ensemble_only:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", dev)
        X = torch.as_tensor(X_np, device=dev).permute(0, 3, 1, 2).contiguous()      # uint8 NCHW
        Xte = torch.as_tensor(Xte_np, device=dev).permute(0, 3, 1, 2).contiguous()
        y = torch.as_tensor(y_np, device=dev)
        mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
        for name in args.models:
            run_model(name, X, y_np, y, Xte, args, dev, mean, std)
            if dev == "cuda":
                torch.cuda.empty_cache()

    ensemble(args, y_np, test_ids, d)


if __name__ == "__main__":
    main()