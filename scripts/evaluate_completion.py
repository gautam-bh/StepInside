"""Eight fixed known-region holdouts on one hallway; not a held-out-view benchmark.

Prepares targets at physical-aspect 512-side resolution, erases hidden RGB before
preprocessing, and scores only newly hidden observed pixels. No hand-selected
donor restrictions or expanded rectangular diffusion masks are used here.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tip.completion import surface_size, prepare_surface, composite_surface, load_pipeline, inpaint, plane_seed, MODEL_ID, MODEL_REVISION
from tip.patch_completion import patch_fill
from tip.textures import push_pull_fill
from tip.evaluation import hide_region, masked_metrics


def prepare_cases(scene, config, out):
    meta=json.loads((scene/'scene.json').read_text())
    planes={p['name']:p for p in meta['planes']}
    specs=[('plaster','s0_right',(0.75,0.45)), ('board','s0_left',(0.65,0.4)),
           ('floor','s0_floor',(0.5,0.55)), ('ceiling','s0_ceiling',(0.5,0.45))]
    cases=[]
    for label,name,center in specs:
        p=planes[name];raw=Image.open(scene/p['texture']).convert('RGBA');size=surface_size(p,512)
        known=np.asarray(raw)[...,3]==255
        valid=np.asarray(Image.fromarray(known.astype(np.uint8)*255).resize(size,Image.Resampling.BOX))==255
        rgb=np.asarray(raw.convert('RGB').resize(size,Image.Resampling.LANCZOS))
        # Conservative margin excludes interpolation near actual unknown areas.
        valid=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
        truth=np.dstack([rgb,valid.astype(np.uint8)*255]);truth[~valid]=0
        for side in (32,64):
            sums=cv2.matchTemplate(valid.astype(np.float32),np.ones((side,side),np.float32),cv2.TM_CCORR)
            ys,xs=np.where(sums>=side*side-0.1)
            if not len(xs):raise ValueError(f'No observed {side}-pixel holdout for {label}')
            j=np.argmin((xs+side/2-center[0]*size[0])**2+(ys+side/2-center[1]*size[1])**2)
            x,y=int(xs[j]),int(ys[j]);rect=[x,y,x+side,y+side]
            hidden,mask=hide_region(truth,rect)
            name_case=f'{label}_{side}';d=out/name_case;d.mkdir(parents=True,exist_ok=True)
            Image.fromarray(truth).save(d/'truth.png');Image.fromarray(hidden).save(d/'input.png')
            Image.fromarray(mask.astype(np.uint8)*255).save(d/'holdout.png')
            cases.append(dict(id=name_case,plane=p,rectangle=rect,category=label,prompt=config['prompts'][name],
                negative_prompt=config.get('negative_prompts',{}).get(name,config.get('negative_prompt','')),
                seed=plane_seed(180,name_case),input_sha256=hashlib.sha256(hidden.tobytes()).hexdigest()))
    return dict(model=MODEL_ID,revision=MODEL_REVISION,steps=25,guidance=6,seed=180,
        working_max_side=512,cases=cases,
        scope='Eight nested masks across four regions of one previously used hallway; descriptive pilot only.',
        scoring='MAE and PSNR on newly hidden known pixels only. RGB targets erased before filling.',
        conditioning='Fixed prompts; no donor-region restrictions, no expanded inference rectangles; diffusion dilation=4.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scene',type=Path);ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    config=json.loads(a.config.read_text())
    spec_path=a.out/'experiment.json'
    if spec_path.exists():spec=json.loads(spec_path.read_text())
    else:
        spec=prepare_cases(a.scene,config,a.out)
        spec_path.write_text(json.dumps(spec,indent=2)+'\n')
    if a.prepare_only:
        print('Frozen',len(spec['cases']),'cases in',spec_path);return
    pipe=None;rows=[]
    for case in spec['cases']:
        d=a.out/case['id'];raw=Image.open(d/'input.png').convert('RGBA')
        arr=np.asarray(raw);truth=np.asarray(Image.open(d/'truth.png').convert('RGB'))
        mask=np.asarray(Image.open(d/'holdout.png'))>0
        assert hashlib.sha256(arr.tobytes()).hexdigest()==case['input_sha256']
        assert (arr[mask]==0).all()
        for method in ('simple','patch','diffusion'):
            record_path=d/(method+'.json');image_path=d/(method+'.png')
            if record_path.exists() and image_path.exists():
                rows.append(json.loads(record_path.read_text()));continue
            if method=='diffusion' and pipe is None:pipe,device=load_pipeline('cpu')
            start=time.monotonic()
            if method=='simple':
                result=Image.fromarray(np.round(np.clip(push_pull_fill(arr.astype(np.float32)/255)[...,:3],0,1)*255).astype(np.uint8))
            elif method=='patch':
                result,_,_=patch_fill(raw,case['plane'],512,25,
                    0.2 if case['category'] in ('plaster','board') else 0)
            else:
                im,m,size=prepare_surface(raw,case['plane'],512)
                generated=inpaint(pipe,im,m,case['prompt'],case['negative_prompt'],case['seed'],25,6)
                result=composite_surface(raw,generated,size)
            seconds=time.monotonic()-start;result.save(image_path)
            prediction=np.asarray(result)
            observed=arr[...,3]==255
            assert np.array_equal(prediction[observed],arr[...,:3][observed])
            row=dict(case=case['id'],method=method,seconds=round(seconds,3),**masked_metrics(truth,prediction,mask))
            record_path.write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
            print(row,flush=True)
    aggregate={}
    for method in ('simple','patch','diffusion'):
        rr=[r for r in rows if r['method']==method];n=sum(r['pixels'] for r in rr)
        mse=sum(r['mse_255']*r['pixels'] for r in rr)/n
        aggregate[method]=dict(mae_255=sum(r['mae_255']*r['pixels'] for r in rr)/n,
            psnr_db=10*np.log10(255**2/mse),seconds=sum(r['seconds'] for r in rr))
    (a.out/'results.json').write_text(json.dumps(dict(scope=spec['scope'],aggregation='pixel-weighted across all masks; nested targets overlap',aggregate=aggregate,rows=rows),indent=2)+'\n')
    import csv
    with (a.out/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sheet=Image.new('RGB',(4*240,len(spec['cases'])*264),'#171717');draw=ImageDraw.Draw(sheet)
    for i,case in enumerate(spec['cases']):
        x0,y0,x1,y1=case['rectangle'];box=(max(0,x0-16),max(0,y0-16),x1+16,y1+16)
        for j,method in enumerate(('truth','simple','patch','diffusion')):
            im=Image.open(a.out/case['id']/(method+'.png')).convert('RGB').crop(box).resize((240,240))
            sheet.paste(im,(j*240,i*264+24));draw.text((j*240+5,i*264+6),case['id']+' / '+method,fill='white')
    sheet.save(a.out/'holdout_comparison.jpg',quality=94)
    print('Aggregate:',json.dumps(aggregate),flush=True)


if __name__=='__main__':main()
