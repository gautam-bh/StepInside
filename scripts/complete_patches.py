"""Add a classical patch-compositing baseline to an existing completed scene.

python scripts/complete_patches.py scenes/hallway_auto_completion \
    --config configs/hallway_diffusion.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tip.patch_completion import patch_fill


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--max-side", default=512, type=int)
    ap.add_argument("--patch-size", default=25, type=int)
    a = ap.parse_args()
    meta = json.loads((a.scene/"scene.json").read_text())
    config = json.loads(a.config.read_text())
    chosen = config["prompts"]
    manifest = {"schema":1, "surfaces":{}}
    for p in meta["planes"]:
        if p["name"] not in chosen:
            continue
        if p["kind"] != "box":
            ap.error("Only planar box surfaces are supported")
        raw_path = a.scene/p["texture"]
        start = time.monotonic()
        result, preview, record = patch_fill(Image.open(raw_path), p, a.max_side,
            a.patch_size, row_weight=0.2 if p["name"].endswith(("left","right")) else 0.0,
            donor_regions=config.get("donor_regions", {}).get(p["name"], []))
        filename = p["name"]+"_patch.png"
        result.save(a.scene/filename)
        diag = a.scene/"patch_inputs"
        diag.mkdir(exist_ok=True)
        preview.save(diag/(p["name"]+"_working.png"))
        record.update(seconds=round(time.monotonic()-start,2), output=filename,
            source_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
        manifest["surfaces"][p["name"]] = record
        p["texture_patch"] = filename
        print(p["name"], record["seconds"], "seconds,", len(record["patches"]), "patches", flush=True)
    meta["patch_completion"] = {"manifest":"patch_completion.json", "surfaces":sorted(manifest["surfaces"]),
        "fallback":"push-pull for surfaces without texture_patch"}
    (a.scene/"patch_completion.json").write_text(json.dumps(manifest,indent=2)+"\n")
    tmp = a.scene/"scene.patch.tmp"
    tmp.write_text(json.dumps(meta,indent=2)+"\n")
    tmp.replace(a.scene/"scene.json")


if __name__ == "__main__":
    main()
