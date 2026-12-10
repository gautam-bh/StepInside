"""Diffusion completion helpers. Model imports are lazy; the TIP baseline stays light.

Raw scene PNGs use alpha=0 for unknown texels. Diffusers uses white=replace.
Inference runs at the surface's physical aspect ratio, then results are mapped
back to the exported texture. Observed texels are preserved exactly.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from PIL import Image, ImageFilter

from .textures import push_pull_fill

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
MODEL_REVISION = "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"


def surface_size(plane, max_side=512):
    if max_side < 64 or max_side % 8:
        raise ValueError("max_side must be a multiple of 8, at least 64")
    c = np.asarray(plane["corners"], float)
    width, height = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])
    if min(width, height) <= 0:
        raise ValueError("surface has zero physical size")
    scale = max_side / max(width, height)
    return max(8, round(width * scale)), max(8, round(height * scale))


def prepare_surface(raw: Image.Image, plane, max_side=512, mask_dilate=4, mask_rectangles=False, inference_regions=()):
    rgba = np.asarray(raw.convert("RGBA"))
    hole = rgba[..., 3] < 128
    if not hole.any() or hole.all():
        raise ValueError("surface must contain both known and unknown texels")
    size = surface_size(plane, max_side)
    baseline = push_pull_fill(rgba.astype(np.float32) / 255)
    rgb = Image.fromarray(np.round(np.clip(baseline[..., :3], 0, 1) * 255).astype(np.uint8))
    image = rgb.resize(size, Image.Resampling.LANCZOS)
    # BOX keeps small holes from disappearing when downsampling; any coverage is unknown.
    mask = Image.fromarray(hole.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
    mask = mask.point(lambda x: 255 if x else 0)
    if mask_dilate:
        mask = mask.filter(ImageFilter.MaxFilter(2 * mask_dilate + 1))
    if mask_rectangles:
        # A silhouette-shaped mask can encourage the model to replace the removed
        # object with another object. Hide that shape during inference only.
        # The final composite still modifies strictly the original alpha holes.
        import cv2
        m = np.asarray(mask).copy()
        _, _, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
        for x, y, w, h, area in stats[1:]:
            if area < 16:
                continue
            pad = 16
            m[max(0,y-pad):min(m.shape[0],y+h+pad), max(0,x-pad):min(m.shape[1],x+w+pad)] = 255
        mask = Image.fromarray(m)
    if inference_regions:
        from PIL import ImageDraw
        draw = ImageDraw.Draw(mask)
        for x0,y0,x1,y1 in inference_regions:
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("inference regions must be normalized [x0,y0,x1,y1] rectangles")
            draw.rectangle((int(x0*size[0]), int(y0*size[1]),
                            math.ceil(x1*size[0])-1, math.ceil(y1*size[1])-1), fill=255)
    # Pad, don't stretch, to the VAE's multiple-of-eight dimensions.
    w, h = size
    pw, ph = math.ceil(w / 8) * 8, math.ceil(h / 8) * 8
    image = Image.fromarray(np.pad(np.asarray(image), ((0, ph-h), (0, pw-w), (0, 0)), mode="edge"))
    mask = Image.fromarray(np.pad(np.asarray(mask), ((0, ph-h), (0, pw-w)), mode="edge"))
    return image, mask, size


def composite_surface(raw: Image.Image, generated: Image.Image, content_size):
    rgba = np.asarray(raw.convert("RGBA"))
    hole = rgba[..., 3] < 128
    generated = generated.convert("RGB").crop((0, 0, *content_size))
    filled = np.asarray(generated.resize(raw.size, Image.Resampling.LANCZOS)).copy()
    filled[~hole] = rgba[..., :3][~hole]
    return Image.fromarray(filled)


def plane_seed(seed, name):
    return (seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)) % (2**31)


def load_pipeline(device="auto", model=MODEL_ID, revision=MODEL_REVISION, cache_dir=None, threads=5, fp32=False):
    import torch
    from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal is unavailable in this process. Run in a normal Mac terminal or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(threads)
    # fp16 on Apple MPS can give NaN images (flagged as unsafe), so fp32 is opt-in there.
    dtype = torch.float32 if device == "cpu" or fp32 else torch.float16
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model, revision=revision, variant="fp16", torch_dtype=dtype,
        use_safetensors=True, cache_dir=cache_dir,
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if device == "mps":
        pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    return pipe, device


def inpaint(pipe, image, mask, prompt, negative_prompt, seed, steps=25, guidance=6.0):
    import torch

    result = pipe(
        prompt=prompt, negative_prompt=negative_prompt, image=image, mask_image=mask,
        width=image.width, height=image.height, num_inference_steps=steps,
        guidance_scale=guidance, strength=1.0,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    if result.nsfw_content_detected and any(result.nsfw_content_detected):
        raise RuntimeError("Model safety checker flagged this output; no completed texture was saved.")
    return result.images[0]
