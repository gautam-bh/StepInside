"""Check holdout exclusion and score semantics without loading a model."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tip.evaluation import hide_region,masked_metrics
from tip.completion import prepare_surface
from tip.patch_completion import patch_fill


def test_hidden_pixels_do_not_leak():
    a=np.full((64,128,4),255,np.uint8);a[...,:3]=180
    b=a.copy();b[24:40,50:66,:3]=[255,0,0]
    ha,mask=hide_region(a,[50,24,66,40]);hb,_=hide_region(b,[50,24,66,40])
    assert np.array_equal(ha,hb)
    p={'corners':[[0,0,0],[2,0,0],[2,1,0],[0,1,0]]}
    ia,ma,_=prepare_surface(Image.fromarray(ha),p,128)
    ib,mb,_=prepare_surface(Image.fromarray(hb),p,128)
    assert np.array_equal(ia,ib) and np.array_equal(ma,mb)
    pa,_,_=patch_fill(Image.fromarray(ha),p,128,9)
    pb,_,_=patch_fill(Image.fromarray(hb),p,128,9)
    assert np.array_equal(pa,pb)


def test_metrics_only_score_mask():
    truth=np.full((8,8,3),100,np.uint8);pred=np.full_like(truth,255)
    mask=np.zeros((8,8),bool);mask[2:4,2:4]=True;pred[mask]=110
    result=masked_metrics(truth,pred,mask)
    assert result['mae_255']==10 and result['mse_255']==100 and result['pixels']==4
    assert abs(result['psnr_db']-28.1308036)<1e-6


def test_reject_unknown_ground_truth():
    a=np.full((8,8,4),255,np.uint8);a[3,3]=0
    try:hide_region(a,[2,2,5,5])
    except ValueError:return
    raise AssertionError('Unknown texels accepted as ground truth')


if __name__=='__main__':
    test_hidden_pixels_do_not_leak();test_metrics_only_score_mask();test_reject_unknown_ground_truth()
    print('3 evaluation tests passed')
