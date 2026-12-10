"""How much a long autoregressive extension drifts, with and without color anchoring.

.venv/bin/python scripts/measure_drift.py scenes/st_augustine_completion s0_left \
    --config configs/st_augustine_completion.json --meters 25

Extends one wall far past the room twice with the same seeds (extend_room.py's
strip loop), once with each strip color matched to the painting and once without,
and records per strip the Lab color distance to the painting next to the edge
(delta E of the means) and the detail ratio (mean Laplacian, 1 = as detailed as
the painting). Writes outputs/walk_mode/drift_<scene>_<surface>.{json,jpg}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from extend_room import TO_CANON, Generator, extend_canon, near_edge
from tip.completion import plane_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("surface")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--meters", type=float, default=25)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=180)
    a = ap.parse_args()
    meta = json.loads((a.scene / "scene.json").read_text())
    config = json.loads(a.config.read_text())
    box = meta["boxes"][0]
    p = next(q for q in meta["planes"] if q["name"] == a.surface)
    edge = near_edge(p["corners"], box["z"][0])
    base = np.ascontiguousarray(TO_CANON[edge](np.asarray(Image.open(a.scene / p.get("texture_diffusion", p["texture_filled"])).convert("RGB"))))
    extra = round(a.meters * base.shape[1] / (box["z"][0] - box["z"][1]))
    gen = Generator(a.device, 25, 6.0, config.get("negative_prompt", ""))
    result, strips = {}, []
    for anchor in (True, False):
        tail, old, drift = extend_canon(gen, base.copy(), extra, config["prompts"][a.surface],
                                        plane_seed(a.seed, a.surface), anchor=anchor)
        result["anchored" if anchor else "not_anchored"] = drift
        strips.append(np.concatenate([base[:, -base.shape[1] // 3:], tail[:, old:]], axis=1))
        print("anchored" if anchor else "not anchored", json.dumps(drift), flush=True)
    out = ROOT / "outputs" / "walk_mode"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"drift_{a.scene.name}_{a.surface}"
    result.update(scene=a.scene.name, surface=a.surface, meters=a.meters, sd_calls=gen.calls,
                  sd_seconds=round(gen.seconds, 1), flagged=gen.flagged)
    (out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    sheet = np.concatenate([strips[0], np.full((12, strips[0].shape[1], 3), 255, np.uint8), strips[1]], axis=0)
    scale = min(1.0, 2400 / sheet.shape[1])
    Image.fromarray(sheet).resize((round(sheet.shape[1] * scale), round(sheet.shape[0] * scale))).save(out / f"{stem}.jpg", quality=88)
    print("Wrote", out / f"{stem}.json")


if __name__ == "__main__":
    main()
