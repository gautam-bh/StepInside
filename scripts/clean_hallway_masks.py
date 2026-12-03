"""Remove manually traced accessories from room textures; retain as cutouts.

Preserves every original mesh and its texture. Writes a separate scene and
matching annotation so comparison rendering uses the same added cutout geometry.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tip import load_annotation,build_scene
from tip.annotations import Foreground
from tip.geometry import foreground_plane,project
from tip.export import to_three
from tip.textures import polygon_mask,foreground_texture,load_image,push_pull_fill,to_pil


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'scenes/hallway_auto_clean')
    a=ap.parse_args()
    if a.out.exists():ap.error('Choose a new output directory; source scenes are never overwritten')
    src=ROOT/'scenes/hallway_auto';meta=json.loads((src/'scene.json').read_text())
    ann_path=ROOT/'data/annotations/hallway_auto.json';ann_json=json.loads(ann_path.read_text())
    ann=load_annotation(ann_path);image=load_image(ROOT/ann.image)
    scene=build_scene(ann,meta['width'],meta['height']);planes={p.name:p for p in scene.planes}
    cfg=json.loads((ROOT/'configs/hallway_accessories.json').read_text())
    rgb=np.round(image*255).astype(np.uint8)
    accessory_masks=[]
    for item in cfg['accessories']:
        poly=polygon_mask([item['polygon']],scene.width,scene.height)
        poly_coords=np.asarray(item['polygon']);lo=np.maximum(np.floor(poly_coords.min(0)).astype(int)-12,0)
        hi=np.minimum(np.ceil(poly_coords.max(0)).astype(int)+13,[scene.width,scene.height])
        x0,y0=lo;x1,y1=hi;region=rgb[y0:y1,x0:x1];pm=poly[y0:y1,x0:x1]
        labels=np.full(pm.shape,cv2.GC_BGD,np.uint8)
        labels[cv2.dilate(pm.astype(np.uint8),np.ones((9,9),np.uint8))>0]=cv2.GC_PR_BGD
        labels[pm]=cv2.GC_PR_FGD
        if item['name']=='yellow_tag':
            seed=(region[...,0]>130)&(region[...,1]>90)&(region[...,2]<125)
        else:seed=region.max(axis=2)<110
        labels[pm&seed]=cv2.GC_FGD
        cv2.setRNGSeed(180)
        cv2.grabCut(region,labels,None,np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_MASK)
        refined=pm & np.isin(labels,[cv2.GC_FGD,cv2.GC_PR_FGD])
        full=np.zeros((scene.height,scene.width),bool);full[y0:y1,x0:x1]=refined
        accessory_masks.append(full)
    # Dilate background removal slightly to avoid leaving antialiased hose rims.
    mask=cv2.dilate(np.logical_or.reduce(accessory_masks).astype(np.uint8),np.ones((7,7),np.uint8))>0
    shutil.copytree(src,a.out)
    changed={}
    for p in meta['planes']:
        if p['name'] not in ('s0_right','s0_floor'):continue
        raw=np.asarray(Image.open(src/p['texture']).convert('RGBA')).copy();h,w=raw.shape[:2]
        s,t=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
        u,v=project(planes[p['name']].point(s,t),scene.focal,scene.principal)
        xi=np.clip(np.rint(u).astype(int),0,scene.width-1);yi=np.clip(np.rint(v).astype(int),0,scene.height-1)
        remove=mask[yi,xi] & (raw[...,3]>0)
        changed[p['name']]=int(remove.sum());raw[remove]=0
        Image.fromarray(raw).save(a.out/p['texture'])
        to_pil(push_pull_fill(raw.astype(np.float32)/255)).convert('RGB').save(a.out/p['texture_filled'],quality=92)
        p['hole_fraction']=round(float((raw[...,3]<128).mean()),4)
    for item,accessory_mask in zip(cfg['accessories'],accessory_masks):
        solid=planes[item['solid']]
        # Match the existing mesh axis depth, rather than putting the hose on the wall.
        contact=float(scene.principal[1]+scene.focal*(-scene.yf)/solid.az)
        fg=Foreground(item['name'],item['polygon'],contact)
        plane=foreground_plane(fg,scene)
        tex=foreground_texture(fg.polygon,image)
        poly=np.asarray(fg.polygon);x0,y0=np.floor(poly.min(0)).astype(int)
        h,w=tex.shape[:2];tex[~accessory_mask[y0:y0+h,x0:x0+w]]=0
        filename=plane.name+'.png';to_pil(tex).save(a.out/filename)
        meta['planes'].append(dict(name=plane.name,kind='foreground',segment=0,
            corners=[to_three(c) for c in plane.corners],texture=filename,
            hole_fraction=round(float((tex[...,3]<.5).mean()),4)))
        ann_json['foreground'].append(dict(name=fg.name,polygon=fg.polygon,contact_y=contact))
    meta['mask_cleanup']=dict(config='configs/hallway_accessories.json',removed_texels=changed,
        note='Original rotational meshes unchanged; three manually outlined, GrabCut-refined accessory cutouts added. Cutouts remain approximate planar geometry.')
    (a.out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
    (ROOT/'data/annotations/hallway_auto_clean.json').write_text(json.dumps(ann_json,indent=2)+'\n')
    overlay=np.round(image*255).astype(np.uint8);overlay[mask]=[255,0,255]
    Image.fromarray(overlay).save(a.out/'accessory_mask_preview.jpg')
    print(json.dumps(meta['mask_cleanup'],indent=2))


if __name__=='__main__':main()
