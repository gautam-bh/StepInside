"""Complete selected planar textures in a COPY of a built scene.

python scripts/complete_scene.py scenes/hallway --out scenes/hallway_diffusion \
    --config configs/hallway_diffusion.json --device auto

Unknown/unselected surfaces retain the baseline. The manifest records exactly
which surfaces received diffusion. --resume checks source + settings hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tip.completion import (MODEL_ID, MODEL_REVISION, composite_surface, inpaint,
                            load_pipeline, plane_seed, prepare_surface)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--planes", nargs="+", help="Override config surface selection")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=180)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--cache-dir")
    ap.add_argument("--fp32", action="store_true", help="float32 on a GPU (fp16 gives NaN images on some Macs)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, out = a.scene.resolve(), a.out.resolve()
    if src == out:
        ap.error("--out must differ from the source scene")
    if a.steps < 1:
        ap.error("--steps must be positive")
    config = json.loads(a.config.read_text())
    original = json.loads((src / "scene.json").read_text())
    chosen = a.planes or list(config["prompts"])
    planes = {p["name"]: p for p in original["planes"]}
    for name in chosen:
        if name not in planes or "corners" not in planes[name] or planes[name]["kind"] != "box":
            ap.error(f"{name} is not a planar scene surface")
        if name not in config["prompts"]:
            ap.error(f"Missing prompt for {name}")
    base_settings = dict(model=MODEL_ID, revision=MODEL_REVISION, steps=a.steps,
                    guidance=a.guidance, max_side=a.max_side, seed=a.seed, mask_dilate=4,
                    scheduler="DPMSolverMultistepScheduler", negative_prompt=config.get("negative_prompt", ""))
    if a.fp32:
        base_settings["dtype"] = "float32"
    if a.dry_run:
        for name in chosen:
            raw = Image.open(src / planes[name]["texture"]).convert("RGBA")
            image, mask, size = prepare_surface(raw, planes[name], a.max_side,
                mask_rectangles=name in config.get("rectangular_masks", []),
                inference_regions=config.get("inference_regions", {}).get(name, []))
            print(name, "model size", image.size, "surface size", size,
                  "mask fraction", round(float((np.asarray(mask) > 0).mean()), 3))
        return
    if out.exists() and not a.resume:
        ap.error("Output exists; use a fresh directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "completion.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"schema": 1, "surfaces": {}}
    meta_path = out / "scene.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else original
    source_hash = hashlib.sha256((src / "scene.json").read_bytes()).hexdigest()
    if manifest.get("source_hash", source_hash) != source_hash:
        ap.error("Source scene changed; use a fresh output directory")
    manifest.update(source_scene=src.name, source_hash=source_hash)
    refs = {p[k] for p in original["planes"] for k in ("texture", "texture_filled") if k in p}
    for filename in sorted(refs | {"input.jpg"}):
        if (src / filename).exists():
            shutil.copy2(src / filename, out / filename)
    by_name = {p["name"]: p for p in meta["planes"]}
    pipe = None
    for name in chosen:
        plane = planes[name]
        settings = dict(base_settings, negative_prompt=config.get("negative_prompts", {}).get(
            name, base_settings["negative_prompt"]))
        settings["mask_rectangles"] = name in config.get("rectangular_masks", [])
        regions = config.get("inference_regions", {}).get(name, [])
        if regions:
            settings["inference_regions"] = regions
        raw_path = src / plane["texture"]
        prompt = config["prompts"][name]
        fingerprint = hashlib.sha256(raw_path.read_bytes() + json.dumps(
            dict(settings=settings, plane=plane, prompt=prompt), sort_keys=True).encode()).hexdigest()
        old = manifest["surfaces"].get(name)
        if a.resume and old and old["fingerprint"] == fingerprint and (out / old["output"]).exists():
            print("Resume: already complete", name, flush=True)
            continue
        raw = Image.open(raw_path).convert("RGBA")
        image, mask, size = prepare_surface(raw, plane, a.max_side,
            mask_rectangles=settings["mask_rectangles"], inference_regions=regions)
        diag = out / "completion_inputs"
        diag.mkdir(exist_ok=True)
        image.save(diag / f"{name}_input.png")
        mask.save(diag / f"{name}_mask.png")
        if pipe is None:
            pipe, device = load_pipeline(a.device, cache_dir=a.cache_dir, threads=a.threads, fp32=a.fp32)
            print("Inference device:", device, flush=True)
        seed = plane_seed(a.seed, name)
        print(f"Completing {name}: {image.size}, {a.steps} steps, seed {seed}", flush=True)
        start = time.monotonic()
        generated = inpaint(pipe, image, mask, prompt, settings["negative_prompt"], seed, a.steps, a.guidance)
        generated.save(diag / f"{name}_generated.png")
        result = composite_surface(raw, generated, size)
        filename = f"{name}_diffusion.png"
        result.save(out / filename)
        by_name[name]["texture_diffusion"] = filename
        manifest["surfaces"][name] = dict(settings, prompt=prompt, actual_seed=seed,
            device=device, seconds=round(time.monotonic()-start, 2), fingerprint=fingerprint,
            output=filename, inference_size=list(image.size), content_size=list(size))
        meta["completion"] = {"method": "diffusion", "manifest": "completion.json",
                              "surfaces": sorted(manifest["surfaces"]),
                              "fallback": "push-pull for surfaces without texture_diffusion"}
        atomic_json(manifest_path, manifest)
        atomic_json(meta_path, meta)
        print("Saved", out / filename, flush=True)
    print("Scene ready:", out, flush=True)


if __name__ == "__main__":
    main()
