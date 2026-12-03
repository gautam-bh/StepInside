"""Deterministic exemplar-patch completion of rectified surface textures.

Donors come only from fully observed patches of the same surface. Boundary
patches are matched by masked RGB SSD, with a vertical displacement penalty on
walls to encourage horizontal structure. This is a simple baseline, not a full
PatchMatch or Criminisi implementation. It does not use a generative model.
"""
import cv2
import numpy as np
from PIL import Image

from .completion import surface_size, composite_surface
from .textures import push_pull_fill


def patch_fill(raw, plane, max_side=512, patch_size=25, row_weight=0.2, donor_regions=()):
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError("patch_size must be odd and at least 3")
    rgba = np.asarray(raw.convert("RGBA"))
    known_full = rgba[..., 3] >= 128
    if not known_full.any() or known_full.all():
        raise ValueError("surface must contain observed pixels and holes")
    size = surface_size(plane, max_side)
    # Use the same physical-aspect working resolution as diffusion. Conservative
    # validity prevents donors from including partially covered hole pixels.
    known = np.asarray(Image.fromarray(known_full.astype(np.uint8)*255).resize(
        size, Image.Resampling.BOX)) == 255
    baseline = push_pull_fill(rgba.astype(np.float32)/255)[..., :3]
    initial = Image.fromarray(np.round(baseline*255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
    source = np.asarray(initial).astype(np.float32)/255
    canvas = source.copy()
    h, w = known.shape
    donor_known = known.copy()
    if donor_regions:
        allowed = np.zeros_like(known)
        for x0,y0,x1,y1 in donor_regions:
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("donor regions must be normalized [x0,y0,x1,y1] rectangles")
            allowed[int(y0*h):int(y1*h),int(x0*w):int(x1*w)] = True
        donor_known &= allowed
    k = min(patch_size, min(h, w)//2*2-1)
    # Reduce the patch if there is no fully observed donor at the desired size.
    while k >= 3:
        valid = cv2.matchTemplate(donor_known.astype(np.float32), np.ones((k,k), np.float32), cv2.TM_CCORR) >= k*k-0.1
        if valid.any():
            break
        k -= 2
    if k < 3:
        raise ValueError("No fully observed 3x3 donor patch; cannot run patch baseline")
    r = k//2
    filled = known.copy()
    records = []
    yy, xx = np.mgrid[:k, :k]
    feather = np.minimum.reduce([yy+1, xx+1, k-yy, k-xx]).astype(np.float32)
    feather = np.clip(feather/4, 0, 1)[..., None]
    while not filled.all():
        context = cv2.boxFilter(filled.astype(np.float32), -1, (k,k), normalize=False, borderType=cv2.BORDER_CONSTANT)
        context[filled] = -1
        cy, cx = np.unravel_index(np.argmax(context), context.shape)
        y, x = int(np.clip(cy-r, 0, h-k)), int(np.clip(cx-r, 0, w-k))
        target = canvas[y:y+k, x:x+k]
        available = filled[y:y+k, x:x+k]
        mask = np.repeat(available[...,None], 3, axis=2).astype(np.float32)
        score = cv2.matchTemplate(source, target, cv2.TM_SQDIFF, mask=mask)
        score = np.maximum(score, 0) / max(1, int(available.sum())*3)
        score += row_weight * ((np.arange(score.shape[0])[:,None]-y)/h)**2
        score[~valid] = np.inf
        sy, sx = np.unravel_index(np.argmin(score), score.shape)
        donor = source[sy:sy+k, sx:sx+k]
        observed = known[y:y+k, x:x+k]
        # Feather overlaps only in synthesized areas; original pixels are fixed.
        alpha = np.where(available[...,None], feather, 1.0)
        blend = target*(1-alpha) + donor*alpha
        target[:] = np.where(observed[...,None], target, blend)
        n = int((~available).sum())
        available[:] = True
        records.append(dict(target=[x,y], source=[int(sx),int(sy)], newly_filled=n))
        if n == 0:
            raise RuntimeError("Patch completion made no progress")
    generated = Image.fromarray(np.round(np.clip(canvas,0,1)*255).astype(np.uint8))
    result = composite_surface(raw, generated, size)
    return result, generated, dict(method="exemplar patch copy with feathered overlap",
        working_size=list(size), patch_size=k, row_weight=row_weight, donor_regions=list(donor_regions),
        donor_policy="fully observed patches from the same surface", patches=records)
