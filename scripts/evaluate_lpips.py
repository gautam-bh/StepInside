"""LPIPS for the saved holdout cases, next to the existing MAE/PSNR (which this doesn't touch).

.venv/bin/python scripts/evaluate_lpips.py

Reads outputs/holdout_evaluation/<case>/{truth,holdout,simple,patch,diffusion}.png
and scores a crop around each hidden square, 16 px of context on each side, with
LPIPS (AlexNet). Lower is better. Writes outputs/holdout_lpips.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "outputs" / "holdout_evaluation"
METHODS = ("simple", "patch", "diffusion")
PAD = 16


def to_tensor(img):
    import torch
    a = np.asarray(img.convert("RGB"), np.float32) / 127.5 - 1
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def main():
    import lpips
    import torch

    net = lpips.LPIPS(net="alex", verbose=False)
    rows = []
    for case in sorted(p for p in CASES.iterdir() if (p / "holdout.png").exists()):
        mask = np.asarray(Image.open(case / "holdout.png")) > 0
        ys, xs = np.nonzero(mask)
        box = (max(0, xs.min() - PAD), max(0, ys.min() - PAD), xs.max() + 1 + PAD, ys.max() + 1 + PAD)
        truth = to_tensor(Image.open(case / "truth.png").crop(box))
        for m in METHODS:
            pred = to_tensor(Image.open(case / f"{m}.png").crop(box))
            with torch.no_grad():
                score = float(net(truth, pred))
            rows.append({"case": case.name, "method": m, "lpips": round(score, 4)})
    out = ROOT / "outputs" / "holdout_lpips.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "method", "lpips"])
        w.writeheader()
        w.writerows(rows)
    for m in METHODS:
        vals = [r["lpips"] for r in rows if r["method"] == m]
        no_ceiling = [r["lpips"] for r in rows if r["method"] == m and not r["case"].startswith("ceiling")]
        print(f"{m:9s} mean LPIPS {np.mean(vals):.4f}  without ceiling {np.mean(no_ceiling):.4f}")
    wins = {m: 0 for m in METHODS}
    for case in sorted({r["case"] for r in rows}):
        best = min((r for r in rows if r["case"] == case), key=lambda r: r["lpips"])
        wins[best["method"]] += 1
    print("per-case wins:", wins)
    print("Wrote", out)


if __name__ == "__main__":
    sys.exit(main())
