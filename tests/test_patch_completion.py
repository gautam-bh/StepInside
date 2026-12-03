"""Check completion coverage, donor validity, and preservation on a striped wall."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tip.patch_completion import patch_fill


def test_striped_wall():
    rgba = np.full((64,128,4), 255, np.uint8)
    rgba[:48,:,:3] = [210,190,160]
    rgba[48:,:,:3] = [50,40,30]
    truth = rgba.copy()
    rgba[12:59,50:72] = 0
    plane = dict(corners=[[0,0,0],[2,0,0],[2,1,0],[0,1,0]])
    result, _, record = patch_fill(Image.fromarray(rgba), plane, 128, 13, 1.0)
    rgb = np.asarray(result)
    known = rgba[...,3] > 0
    assert np.array_equal(rgb[known],truth[...,:3][known])
    assert np.max(np.abs(rgb.astype(int)-truth[...,:3].astype(int))) <= 1
    k = record['patch_size']
    assert sum(p['newly_filled'] for p in record['patches']) == (~known).sum()
    for p in record['patches']:
        x,y = p['source']
        assert known[y:y+k,x:x+k].all(), 'donor contains unknown pixels'
    second, _, _ = patch_fill(Image.fromarray(rgba), plane, 128, 13, 1.0)
    assert np.array_equal(rgb,np.asarray(second)), 'baseline is nondeterministic'


def test_border_holes():
    rgba = np.full((32,64,4),255,np.uint8)
    rgba[:,:,:3] = [180,170,160]
    rgba[:,:15] = 0
    plane = dict(corners=[[0,0,0],[2,0,0],[2,1,0],[0,1,0]])
    result,_,record = patch_fill(Image.fromarray(rgba),plane,64,9)
    assert np.max(np.abs(np.asarray(result).astype(int)-[180,170,160])) <= 1
    assert record['patches']


def test_selected_donor_region():
    rgba = np.full((64,128,4),255,np.uint8)
    rgba[:,:,:3] = [180,170,160]
    rgba[:20,:,:3] = [255,0,0]
    rgba[40:55,70:90] = 0
    plane = dict(corners=[[0,0,0],[2,0,0],[2,1,0],[0,1,0]])
    _,_,record = patch_fill(Image.fromarray(rgba),plane,128,9,0,
        donor_regions=[[0,0.4,0.4,0.9]])
    k = record['patch_size']
    for p in record['patches']:
        x,y = p['source']
        assert x >= 0 and x+k <= int(128*0.4)
        assert y >= int(64*0.4) and y+k <= int(64*0.9)


if __name__ == '__main__':
    test_striped_wall()
    test_border_holes()
    test_selected_donor_region()
    print('3 patch-completion tests passed')
