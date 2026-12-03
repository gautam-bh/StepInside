"""Contract checks for mask polarity, physical aspect and original-pixel preservation."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tip.completion import composite_surface, plane_seed, prepare_surface, surface_size

PLANE = {"corners": [[0, 0, 0], [4, 0, 0], [4, 2, 0], [0, 2, 0]]}


def test_physical_aspect_and_mask():
    raw = np.full((100, 100, 4), 255, np.uint8)
    raw[:, :30] = 0
    image, mask, size = prepare_surface(Image.fromarray(raw), PLANE, 256, mask_dilate=0)
    assert size == (256, 128) and image.size == mask.size == size
    m = np.asarray(mask)
    assert (m[:, :70] == 255).all() and (m[:, 90:] == 0).all()


def test_exact_known_pixel_preservation():
    raw = np.random.default_rng(5).integers(0, 256, (61, 83, 4), dtype=np.uint8)
    raw[..., 3] = 255
    raw[20:40, 30:50, 3] = 0
    result = np.asarray(composite_surface(Image.fromarray(raw), Image.new("RGB", (256, 128), "red"), (256, 128)))
    known = raw[..., 3] >= 128
    assert np.array_equal(result[known], raw[..., :3][known])
    assert (result[~known] == [255, 0, 0]).all()


def test_padding_and_seed_order_independence():
    plane = {"corners": [[0,0,0], [4.3,0,0], [4.3,2.8,0], [0,2.8,0]]}
    raw = np.full((100,100,4), 255, np.uint8)
    raw[:10] = 0
    image, mask, size = prepare_surface(Image.fromarray(raw), plane, 512)
    assert image.width % 8 == 0 and image.height % 8 == 0
    assert image.width >= size[0] and image.height >= size[1]
    assert abs(size[0]/size[1] - 4.3/2.8) < 0.01
    assert plane_seed(180, "left") == plane_seed(180, "left") != plane_seed(180, "right")


def test_expanded_mask_only_affects_inference():
    raw = np.full((100, 100, 4), 170, np.uint8)
    raw[..., 3] = 255
    raw[50:70, 45:55, 3] = 0
    image, mask, size = prepare_surface(Image.fromarray(raw), PLANE, 256, mask_rectangles=True)
    assert (np.asarray(mask) > 0).mean() > (raw[..., 3] < 128).mean()
    result = np.asarray(composite_surface(Image.fromarray(raw), Image.new("RGB", image.size, "red"), size))
    known = raw[..., 3] >= 128
    assert np.array_equal(result[known], raw[..., :3][known])


def test_inference_region_preserves_final_target():
    raw = np.full((100,100,4),255,np.uint8)
    raw[80:90,60:70] = 0
    _,mask,size = prepare_surface(Image.fromarray(raw),PLANE,256,
        inference_regions=[[0.4,0.5,0.9,1]])
    assert np.asarray(mask)[70:120,110:220].min() == 255
    result = np.asarray(composite_surface(Image.fromarray(raw),Image.new('RGB',mask.size,'red'),size))
    known = raw[...,3] >= 128
    assert np.array_equal(result[known],raw[...,:3][known])


if __name__ == "__main__":
    tests = [v for k,v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(len(tests), "passed")
