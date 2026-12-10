"""Extend a scene's room past the painting, into a COPY of the scene.

python scripts/extend_room.py scenes/st_augustine_completion --out scenes/st_augustine_extended \
    --config configs/st_augustine_completion.json --behind 2.5

The side walls, floor and ceiling of the first box are continued toward the
original camera and past it, in texture space: a strip at a time, each strip
inpainted by SD 1.5 with the end of the previous one as context. Each new strip
is color matched to the painting's own texels next to the edge, so the
extension doesn't drift in color. A front wall is then generated from the edges
of the walls around it, so walk mode can turn all the way around.

Everything this adds is generated and stays a hole (alpha 0) in the raw
textures, so the viewer's hole view and walk mode readout still count it as
not in the painting. Original texels are never changed.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tip.completion import inpaint, load_pipeline, plane_seed
from tip.textures import push_pull_fill

SIDES = ("s0_floor", "s0_ceiling", "s0_left", "s0_right")
WORK, CONTEXT, BLEND = 512, 192, 24  # model window size, context kept per step, seam blend (working px)

# Rotate a texture so the edge that touches the front of the box is on the right, and back.
TO_CANON = {"right": lambda a: a, "left": lambda a: a[:, ::-1],
            "bottom": lambda a: np.rot90(a, 1), "top": lambda a: np.rot90(a, -1)}
FROM_CANON = {"right": lambda a: a, "left": lambda a: a[:, ::-1],
              "bottom": lambda a: np.rot90(a, -1), "top": lambda a: np.rot90(a, 1)}
EDGES = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}


def near_edge(corners, z0):
    for name, (i, j) in EDGES.items():
        if abs(corners[i][2] - z0) < 1e-3 and abs(corners[j][2] - z0) < 1e-3:
            return name
    raise ValueError("surface doesn't touch the front of the box")


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def to_lab(img):
    # Float CIE Lab (L 0..100), so differences are real delta E units.
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def lab_stats(img):
    lab = to_lab(img).reshape(-1, 3)
    return lab.mean(0), lab.std(0) + 1e-3


def detail(img):
    return float(np.abs(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F)).mean())


def match_color(chunk, ref):
    # Move the chunk's Lab mean onto the reference and pull its contrast toward it.
    mu, sd = lab_stats(chunk)
    ratio = np.clip(ref[1] / sd, 0.7, 1.4)
    lab = (to_lab(chunk) - mu) * ratio + ref[0]
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


class Generator:
    """SD inpainting with a few seeds, since the safety checker sometimes flags texture."""

    def __init__(self, device, steps, guidance, negative):
        self.pipe = None
        self.device, self.steps, self.guidance, self.negative = device, steps, guidance, negative
        self.calls, self.seconds, self.flagged = 0, 0.0, 0

    def __call__(self, image, mask, prompt, seed, negative=None):
        if self.pipe is None:
            self.pipe, self.device = load_pipeline(self.device, fp32=True)
            self.pipe.set_progress_bar_config(disable=True)
        for attempt in range(3):
            start = time.monotonic()
            try:
                out = inpaint(self.pipe, Image.fromarray(image), Image.fromarray(mask), prompt,
                              negative or self.negative, seed + 1000 * attempt, self.steps, self.guidance)
            except RuntimeError:
                self.flagged += 1
                continue
            finally:
                self.calls += 1
                self.seconds += time.monotonic() - start
            return np.asarray(out.convert("RGB"))
        return None


def extend_canon(gen, canon, extra, prompt, seed, anchor=True, negative=None):
    """Continue an H x W texture (near edge on the right) by `extra` columns.

    Works at 512 px height. Returns the last few old columns (cross-faded into
    the new ones) plus the new columns at full height, how many old columns that
    is, and per-strip drift numbers. The texture is None if every seed was flagged.
    """
    H, W = canon.shape[:2]
    s = WORK / H
    work = cv2.resize(canon, (max(CONTEXT, round(W * s)), WORK), interpolation=cv2.INTER_AREA)
    ref_region = work[:, -2 * CONTEXT:]
    ref = lab_stats(ref_region)
    ref_detail = max(detail(ref_region), 1e-6)  # a flat simple fill has no detail at all
    need, start_cols, k, drift = round(extra * s), work.shape[1], 0, []
    while need > 0:
        new = min(WORK - CONTEXT, need)
        ctx = work[:, -CONTEXT:]
        window = np.concatenate([ctx, np.repeat(ctx[:, -1:], WORK - CONTEXT, axis=1)], axis=1)
        mask = np.zeros((WORK, WORK), np.uint8)
        mask[:, CONTEXT - BLEND:] = 255
        out = gen(window, mask, prompt, seed + k, negative)
        if out is None:
            return None, 0, drift
        chunk = out[:, CONTEXT - BLEND:CONTEXT + new]
        if anchor:
            chunk = match_color(chunk, ref)
        # Cross-fade the regenerated seam columns into what was there.
        ramp = np.linspace(0, 1, BLEND)[None, :, None]
        work[:, -BLEND:] = (work[:, -BLEND:] * (1 - ramp) + chunk[:, :BLEND] * ramp).astype(np.uint8)
        body = chunk[:, BLEND:]
        work = np.concatenate([work, body], axis=1)
        mu, _ = lab_stats(body)
        drift.append({"strip": k, "delta_e": round(float(np.linalg.norm(mu - ref[0])), 2),
                      "detail_ratio": round(detail(body) / ref_detail, 3)})
        need -= new
        k += 1
    old = round(BLEND / s)
    tail = cv2.resize(work[:, start_cols - BLEND:], (extra + old, H), interpolation=cv2.INTER_CUBIC)
    return tail, old, drift


def sampler(plane, tex):
    # Look up texels of a rectified plane at 3D points (three.js coordinates).
    tl, tr, _, bl = (np.array(c, float) for c in plane["corners"])
    H, W = tex.shape[:2]
    ux, vy = tr - tl, bl - tl

    def sample(points):
        u = ((points - tl) @ ux) / (ux @ ux)
        v = ((points - tl) @ vy) / (vy @ vy)
        mx = np.clip(u * (W - 1), 0, W - 1).astype(np.float32)
        my = np.clip(v * (H - 1), 0, H - 1).astype(np.float32)
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR)
    return sample


def plane_size(p):
    tl, tr, _, bl = (np.array(c, float) for c in p["corners"])
    return float(np.linalg.norm(tr - tl)), float(np.linalg.norm(bl - tl))


def tile_like(tex, donor, target, limit=2048):
    """The donor's texture repeated (mirrored, so there are no hard seams) over
    the target plane at the donor's texels per meter."""
    (dw, dh), (tw, th) = plane_size(donor), plane_size(target)
    H, W = tex.shape[:2]
    w, h = W / dw * tw, H / dh * th
    k = min(1.0, limit / max(w, h))
    w, h = max(8, round(w * k)), max(8, round(h * k))
    src = cv2.resize(tex, (max(1, round(W * k)), max(1, round(H * k))), interpolation=cv2.INTER_AREA)
    pad = ((0, max(0, h - src.shape[0])), (0, max(0, w - src.shape[1])), (0, 0))
    return np.ascontiguousarray(np.pad(src, pad, mode="symmetric")[:h, :w])


def repeat_period(base, extra):
    """Continue a regular pattern (a tiled floor) by repeating its last period,
    found from the autocorrelation along the extension direction."""
    g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = g[:, -min(g.shape[1], 768):]
    win = win - win.mean()
    ps = np.arange(16, win.shape[1] // 2)
    corr = np.array([(win[:, p:] * win[:, :-p]).mean() / (win[:, p:].std() * win[:, :-p].std() + 1e-6) for p in ps])
    dips = np.flatnonzero((corr[1:-1] < corr[:-2]) & (corr[1:-1] <= corr[2:]))
    first = dips[0] + 1 if len(dips) else 0
    p = int(ps[first + np.argmax(corr[first:])])
    return np.tile(base[:, -p:], (1, -(-extra // p), 1))[:, :extra], p


def front_canvas(box, zf, samplers, w, h, border):
    """Front wall seen from inside, with the walls, floor and ceiling around it
    unfolded onto its edges. Returns the canvas and the mask of filled border."""
    (x0, x1), (y0, y1) = box["x"], box["y"]
    xs = x1 - (np.arange(w) + 0.5) / w * (x1 - x0)
    ys = y1 - (np.arange(h) + 0.5) / h * (y1 - y0)
    X, Y = np.meshgrid(xs, ys)
    canvas = np.zeros((h, w, 3), np.uint8)
    known = np.zeros((h, w), bool)
    parts = [("s0_left", X - x0, lambda d: np.stack([np.full_like(X, x0), Y, zf - d], -1)),
             ("s0_right", x1 - X, lambda d: np.stack([np.full_like(X, x1), Y, zf - d], -1)),
             ("s0_ceiling", y1 - Y, lambda d: np.stack([X, np.full_like(X, y1), zf - d], -1)),
             ("s0_floor", Y - y0, lambda d: np.stack([X, np.full_like(X, y0), zf - d], -1))]
    for name, dist, point in parts:
        sel = (dist < border) & ~known
        if name not in samplers or not sel.any():
            continue
        canvas[sel] = samplers[name](point(dist).astype(np.float64))[sel]
        known |= sel
    return canvas, known


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path, help="completion config with per-surface prompts")
    ap.add_argument("--behind", type=float, default=2.5, help="meters of room behind the original camera")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=180)
    a = ap.parse_args()
    src, out = a.scene.resolve(), a.out.resolve()
    if out.exists():
        ap.error("Output exists; use a fresh directory")
    config = json.loads(a.config.read_text())
    # Prompts the completion config doesn't have (and the front wall's) live in walk_extension.json.
    extra_cfg = json.loads((ROOT / "configs" / "walk_extension.json").read_text()).get(src.name, {})
    prompts = {**config["prompts"], **extra_cfg.get("prompts", {})}
    negatives = {**config.get("negative_prompts", {}), **extra_cfg.get("negative_prompts", {})}
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("completion_inputs", "patch_inputs"))
    meta = json.loads((out / "scene.json").read_text())
    box = meta["boxes"][0]
    z0, zf = box["z"][0], a.behind
    depth = box["z"][0] - box["z"][1]
    planes = {p["name"]: p for p in meta["planes"]}
    gen = Generator(a.device, a.steps, a.guidance, config.get("negative_prompt", ""))
    record = {"behind_m": a.behind, "front_z_before": z0, "steps": a.steps, "guidance": a.guidance,
              "seed": a.seed, "dtype": "float32", "surfaces": {}}
    samplers, filled_samplers = {}, {}
    # Some rooms look better starting from the patch copy fill (plain walls and boards,
    # where SD likes to add furniture). Their extended surfaces then serve both fills.
    use_patch = extra_cfg.get("base") == "patch"
    record["base_fill"] = "patch" if use_patch else "diffusion"

    # A regular tiled floor comes out better from patch copy than from SD, so those
    # planes start from the patch fill in both fills.
    for name in extra_cfg.get("patch_planes", []):
        planes[name]["texture_diffusion"] = planes[name]["texture_patch"]

    # Faces the painting doesn't show at all (the back of a pillar, say) can take
    # the texture of a face it does show, or be generated whole from a prompt.
    for name, donor in extra_cfg.get("copy_from", {}).items():
        if name == "s0_front":
            continue  # built with the front wall below
        p, d = planes[name], planes[donor]
        donor_file = d.get("texture_patch") if use_patch else None
        tex = tile_like(load_rgb(out / (donor_file or d.get("texture_diffusion", d["texture_filled"]))), d, p)
        p["texture_diffusion"] = f"{name}_diffusion.jpg"
        Image.fromarray(tex).save(out / p["texture_diffusion"], quality=92)
        if use_patch:
            p["texture_patch"] = p["texture_diffusion"]
        record["surfaces"][name] = {"copied_from": donor}
    for name, prompt in extra_cfg.get("whole", {}).items():
        p = planes[name]
        k = WORK / max(plane_size(p))
        sw, sh = (max(8, round(v * k / 8) * 8) for v in plane_size(p))
        start = time.monotonic()
        made = gen(np.full((sh, sw, 3), 128, np.uint8), np.full((sh, sw), 255, np.uint8), prompt,
                   plane_seed(a.seed, name + "_whole"), negatives.get(name))
        if made is not None:
            p["texture_diffusion"] = f"{name}_diffusion.jpg"
            Image.fromarray(made).save(out / p["texture_diffusion"], quality=92)
            if use_patch:
                p["texture_patch"] = p["texture_diffusion"]
        record["surfaces"][name] = {"whole_surface_generated": made is not None, "prompt": prompt,
                                    "seconds": round(time.monotonic() - start, 1)}

    for name in SIDES:
        p = planes.get(name)
        if p is None:
            continue
        edge = near_edge(p["corners"], z0)
        raw = np.asarray(Image.open(out / p["texture"]).convert("RGBA"))
        canon_raw = TO_CANON[edge](raw)
        # A surface the painting barely shows can have a tiny texture; bring it up to
        # the model's height first so the added part isn't stretched from a few texels.
        if canon_raw.shape[0] < WORK / 1.5:
            i, j = EDGES[edge]
            near_len = float(np.linalg.norm(np.subtract(p["corners"][i], p["corners"][j])))
            size = (max(8, round(depth * WORK / near_len)), WORK)  # same texels per meter both ways
            canon_raw = cv2.resize(np.ascontiguousarray(canon_raw), size, interpolation=cv2.INTER_NEAREST)
        extra = round((zf - z0) * canon_raw.shape[1] / depth)
        canon_new = np.concatenate([canon_raw, np.zeros((canon_raw.shape[0], extra, 4), np.uint8)], axis=1)
        new_raw = np.ascontiguousarray(FROM_CANON[edge](canon_new))
        Image.fromarray(new_raw).save(out / p["texture"])
        # push_pull_fill crops odd pyramid levels on the right and bottom, which loses
        # texels that are only along those edges, so fill with the known part on the left.
        filled = push_pull_fill(np.ascontiguousarray(canon_new).astype(np.float32) / 255)
        filled = np.round(np.clip(filled[..., :3], 0, 1) * 255).astype(np.uint8)
        filled = np.ascontiguousarray(FROM_CANON[edge](filled))
        Image.fromarray(filled).save(out / p["texture_filled"], quality=92)

        base_file = p.get("texture_diffusion", p["texture_filled"])
        if use_patch and "texture_patch" in p:
            base_file = p["texture_patch"]
        base = TO_CANON[edge](load_rgb(out / base_file))
        if base.shape[:2] != canon_raw.shape[:2]:
            base = cv2.resize(np.ascontiguousarray(base), canon_raw.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        prompt = prompts.get(name, prompts.get("s0_back", ""))
        negative = negatives.get(name)
        start, calls = time.monotonic(), gen.calls
        whole = "texture_diffusion" not in p and (canon_raw[..., 3] < 128).mean() > 0.97
        if whole:
            # The painting shows (almost) none of this surface and its simple fill is
            # just black, so generate all of it before extending it.
            h, w = base.shape[:2]
            k = WORK / max(h, w)
            sw, sh = max(8, round(w * k / 8) * 8), max(8, round(h * k / 8) * 8)
            made = gen(np.full((sh, sw, 3), 128, np.uint8), np.full((sh, sw), 255, np.uint8), prompt,
                       plane_seed(a.seed, name + "_whole"), negative)
            if made is not None:
                base = cv2.resize(made, (w, h), interpolation=cv2.INTER_CUBIC)
        if name in extra_cfg.get("repeat", []):
            # A strictly regular floor (diamond tiles) repeats its own period, so the
            # shadows further in aren't mirrored along with it.
            (tail, period), old, drift = repeat_period(np.ascontiguousarray(base), extra), 0, []
        elif name in extra_cfg.get("tile", []):
            # Mirror the floor the painting shows instead of asking SD to continue a checkerboard.
            tail, old, drift = np.pad(base, ((0, 0), (0, extra), (0, 0)), mode="symmetric")[:, -extra:], 0, []
        else:
            tail, old, drift = extend_canon(gen, np.ascontiguousarray(base), extra, prompt, plane_seed(a.seed, name),
                                            negative=negative)
        info = {"edge": edge, "added_px": extra, "added_m": round(zf - z0, 3), "prompt": prompt, "whole_surface_generated": bool(whole),
                "calls": gen.calls - calls, "seconds": round(time.monotonic() - start, 1), "drift": drift}
        if name in extra_cfg.get("repeat", []):
            info["repeat_period_px"] = period
        if tail is None:
            # Every seed was flagged: keep the simple fill on the new part.
            old = 0
            tail = TO_CANON[edge](filled)[:, base.shape[1]:]
            info["note"] = "every seed was flagged by the safety checker; the added part uses the simple fill"
        ext = np.concatenate([base[:, :base.shape[1] - old], tail], axis=1)
        ext = np.ascontiguousarray(FROM_CANON[edge](ext))
        known = new_raw[..., 3] >= 128
        ext[known] = new_raw[..., :3][known]  # the painting's own texels stay exact
        # The copied textures no longer fit the longer surface. JPEG keeps the repo small.
        for key in ("texture_diffusion", "texture_patch"):
            if key in p:
                (out / p.pop(key)).unlink(missing_ok=True)
        p["texture_diffusion"] = f"{name}_diffusion.jpg"
        Image.fromarray(ext).save(out / p["texture_diffusion"], quality=92)
        if use_patch:
            p["texture_patch"] = p["texture_diffusion"]
        # Move the near edge to the new front.
        for i in EDGES[edge]:
            p["corners"][i][2] = zf
        p["hole_fraction"] = round(float((new_raw[..., 3] < 128).mean()), 4)
        samplers[name] = sampler(p, load_rgb(out / p.get("texture_diffusion", p["texture_filled"])))
        filled_samplers[name] = sampler(p, filled)
        record["surfaces"][name] = info
        print(name, json.dumps({k: v for k, v in info.items() if k != "prompt"}), flush=True)

    box["z"][0] = zf
    # Front wall: about the walls' texel density, at most 1024 px wide.
    left = planes.get("s0_left") or planes.get("s0_right")
    ppm = Image.open(out / left["texture"]).size[1] / (box["y"][1] - box["y"][0])
    width_m, height_m = box["x"][1] - box["x"][0], box["y"][1] - box["y"][0]
    ppm = min(ppm, 1024 / width_m, 1024 / height_m)
    w, h = round(width_m * ppm), round(height_m * ppm)
    border = 0.12 * min(width_m, height_m)
    canvas, known = front_canvas(box, zf, samplers, w, h, border)
    fcanvas, _ = front_canvas(box, zf, filled_samplers, w, h, border)
    rgba = np.dstack([fcanvas, known.astype(np.uint8) * 255]).astype(np.float32) / 255
    front_filled = np.round(np.clip(push_pull_fill(rgba)[..., :3], 0, 1) * 255).astype(np.uint8)
    Image.fromarray(front_filled).save(out / "s0_front_filled.jpg", quality=92)
    Image.fromarray(np.zeros((h, w, 4), np.uint8)).save(out / "s0_front.png")

    scale = WORK / max(w, h)
    sw, sh = max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)
    small = cv2.resize(np.where(known[..., None], canvas, front_filled), (sw, sh), interpolation=cv2.INTER_AREA)
    mask = cv2.resize((~known).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    prompt = extra_cfg.get("front_prompt", prompts.get("s0_back", prompts.get("s0_left", "")))
    start = time.monotonic()
    x0, x1 = box["x"]
    y0, y1 = box["y"]
    entry = {"name": "s0_front", "kind": "box", "segment": 0, "texture": "s0_front.png",
             "texture_filled": "s0_front_filled.jpg", "hole_fraction": 1.0,
             "corners": [[x1, y1, zf], [x0, y1, zf], [x0, y0, zf], [x1, y0, zf]]}
    donor = extra_cfg.get("copy_from", {}).get("s0_front")
    if donor:
        # A wide, low front wall leaves the model a thin strip to work in, so a room
        # with a plain repeating wall can tile a wall it shows instead.
        d = planes[donor]
        donor_file = d.get("texture_patch") if use_patch else None
        big = cv2.resize(tile_like(load_rgb(out / (donor_file or d.get("texture_diffusion", d["texture_filled"]))), d, entry),
                         (w, h), interpolation=cv2.INTER_AREA)
        gen_front, prompt = big, None
    elif extra_cfg.get("front_whole"):
        # The floor can push its own shapes up into the wall (the Poolrooms' pool edge),
        # so make it from the prompt alone; the edges are still blended in below.
        gen_front = gen(np.full_like(small, 128), np.full_like(mask, 255), prompt, plane_seed(a.seed, "s0_front"),
                        negatives.get("s0_front"))
    else:
        gen_front = gen(small, mask, prompt, plane_seed(a.seed, "s0_front"), negatives.get("s0_front"))
    front = {"prompt": prompt, "copied_from": donor, "size": [w, h], "seconds": round(time.monotonic() - start, 1)}
    if gen_front is not None:
        big = cv2.resize(gen_front, (w, h), interpolation=cv2.INTER_CUBIC)
        soft = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 3)[..., None]
        result = (canvas * soft + big * (1 - soft)).astype(np.uint8)
        Image.fromarray(result).save(out / "s0_front_diffusion.jpg", quality=92)
        entry["texture_diffusion"] = "s0_front_diffusion.jpg"
        if use_patch:
            entry["texture_patch"] = entry["texture_diffusion"]
    meta["planes"].append(entry)
    record["front"] = front
    record["sd_calls"], record["sd_seconds"], record["flagged"] = gen.calls, round(gen.seconds, 1), gen.flagged
    meta["extension"] = {"manifest": "extension.json", "behind_m": a.behind,
                         "note": "room extended past the painting; everything added is generated"}
    (out / "extension.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "scene.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("front", json.dumps(front | {"prompt": None}), flush=True)
    print(f"Scene ready: {out} ({gen.calls} SD calls, {gen.seconds:.0f} s, {gen.flagged} flagged)", flush=True)


if __name__ == "__main__":
    main()
