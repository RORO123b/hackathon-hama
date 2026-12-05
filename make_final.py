"""Reface submisiile finale (medie geometrica) din fisierele oof_*.npy / test_*.npy.

Media geometrica = media log-probabilitatilor modelelor; fara parametri invatati.
Pe OOF a fost mereu ~0.05% peste media aritmetica pe aceleasi modele.

    python make_final.py --out predictions        # scrie final/submission_geo_*.csv
(predictions/ = predictiile OOF si test ale tuturor modelelor, antrenate cu solution_Robert.py)
"""
import argparse
import os

import numpy as np
import pandas as pd

from solution_Robert import check_submission, load_data

SETS = {
    # OOF 0.98395 - fisierul final principal
    "geo_6modele": ["convnext_tiny_160", "convnext_tiny_96", "convnext_tiny_96_s7", "effnet_b0_96",
                    "effnet_b0_96_pl", "effnet_b2_160"],
    # OOF 0.9834 - aceleasi 4 modele ca submisia cu 0.98505 pe public (care era media aritmetica)
    "geo_4modele": ["convnext_tiny_160", "convnext_tiny_96", "effnet_b0_96", "effnet_b2_160"],
    # OOF 0.9837
    "geo_7modele_s11": ["convnext_tiny_160", "convnext_tiny_96", "convnext_tiny_96_s7", "effnet_b0_96",
                        "effnet_b0_96_pl", "effnet_b2_160", "convnext_tiny_96_s11_pl"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs", help="folder cu oof_*.npy si test_*.npy")
    ap.add_argument("--data", default=None)
    ap.add_argument("--dest", default="final")
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    d, train, test = load_data(args.data)
    y, ids = train["labels"].ravel(), test["ids"].ravel()

    for name, models in SETS.items():
        missing = [m for m in models if not os.path.exists(os.path.join(args.out, f"test_{m}.npy"))]
        if missing:
            print(f"[{name}] sar peste, lipsesc: {missing}")
            continue

        def geo(kind):
            return np.log(np.stack([np.load(os.path.join(args.out, f"{kind}_{m}.npy")) for m in models])
                          + 1e-6).mean(0)

        print(f"[{name}] OOF acc: {(geo('oof').argmax(1) == y).mean():.5f}")
        path = os.path.join(args.dest, f"submission_{name}.csv")
        pd.DataFrame({"id": ids, "label": geo("test").argmax(1).astype(int)}).to_csv(path, index=False)
        check_submission(path, ids, d)


if __name__ == "__main__":
    main()
