"""Compare surface samples and native XY intersections on real PHerc.1447 gaps."""
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from compare import analyze
from acquire import download,load
import sys
from mend import read_mesh, components

VOLUME = 'PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/'
EXAMPLES = [('20250702235910',5),('20250703025628',3),('20250703034159',16)]


def prepare(seg, index):
    xyz,gap,r,c=next(load(Path(sys.argv[1]),'natural-'+seg))
    xyz=xyz.astype(float)
    assert np.array_equal(xyz[:,:,0]==-1,gap)
    methods, passed, converged, _ = analyze(xyz,gap)
    assert passed
    outputs = []
    for key in ('vc_energy','adaptive'):
        p = xyz.copy()
        p[gap] = methods[key]
        outputs.append(p)
    pts = np.concatenate([x.reshape(-1,3) for x in outputs])
    lo = np.floor((pts.min(0)-8)/128).astype(int)
    hi = np.floor((pts.max(0)+8)/128).astype(int)
    return seg,index,outputs,gap,lo,hi,converged


def blocks(lo,hi):
    return list(itertools.product(*(range(i,j+1) for i,j in zip(lo,hi))))


def key(loc):
    return VOLUME+'/'.join(str(a) for a in loc[::-1])


def volume(lo,hi):
    v = np.zeros(tuple(((hi-lo+1)*128)[::-1]),np.uint8)
    for loc in blocks(lo,hi):
        data,sh = download(key(loc),128**3,expected.get(key(loc)))
        hashes[key(loc)]=sh
        v[tuple(slice(int(i),int(i)+128) for i in ((loc-lo)*128)[::-1])] = np.frombuffer(data,np.uint8).reshape(128,128,128)
    return v


def dense(p):
    # Bilinear map in UV followed by trilinear sampling in the CT scan.
    u,v = (np.linspace(0,n-1,20*(n-1)+1) for n in p.shape[:2])
    a,b = np.meshgrid(u,v,indexing='ij')
    return np.stack([map_coordinates(q,[a,b],order=1) for q in p.transpose(2,0,1)],-1)


def surface(ct,p):
    q = dense(p)
    n = np.cross(np.gradient(q,axis=1),np.gradient(q,axis=0))
    n /= np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
    return np.mean([map_coordinates(ct.astype(np.float32),(q+t*n).transpose(2,0,1)[::-1],order=1) for t in (-1,0,1)],0)


def trace(p,z):
    # Intersect each column of a near-horizontal (in UV) iso-z curve.
    q = dense(p)
    crossings = (q[:-1,:,2]<=z)&(q[1:,:,2]>z)
    i,j = np.nonzero(crossings)
    if len(j)!=q.shape[1] or len(set(j))!=len(j):
        raise ValueError("Expected one rising z crossing per column")
    a,b = q[i,j],q[i+1,j]
    t = ((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
    return (a+t*(b-a))[np.argsort(j),:2]


def stretch(a,span):
    lo,hi = span
    return Image.fromarray(np.clip((a.astype(float)-lo)*255/(hi-lo),0,255).astype(np.uint8)).convert('RGB')


def surface_bar(p,size):
    """Horizontal distance for 0.5 mm, integrating along the underlying mesh."""
    width,height=size
    grid=dense(p)
    h,w=grid.shape[:2]
    row=(height-8.5)*h/height-0.5
    start=8.5*w/width-0.5
    low=int(row)
    line=grid[low]*(low+1-row)+grid[low+1]*(row-low)
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    goal=np.interp(start,np.arange(w),dist)+500/8.64
    if goal>dist[-1]: raise ValueError("Insufficient width for scale bar")
    return (np.interp(goal,dist,np.arange(w))-start)*width/w


def title_font(size):
    for font in ('DejaVuSans.ttf','/System/Library/Fonts/Supplemental/Arial.ttf'):
        try: return ImageFont.truetype(font,size)
        except OSError: pass
    return ImageFont.load_default(size=size)


def render(arr):
    canvas = Image.new("RGB",(1470,1188),"#101922")
    draw = ImageDraw.Draw(canvas)
    draw.text((24,12),"PHerc. 1447   /   Enclosed gaps in three public meshes",fill="white",font=title_font(31))
    draw.text((24,58),"CT at 8.64 µm per voxel. White bars span 0.5 mm. Each row uses the same contrast for all three surface renders.",fill="#c3d1dc",font=title_font(20))
    for j,name in enumerate(("Original surface","VC3D loss  /  SciPy","Adaptive plate","XY section  /  both traces")):
        draw.text((24+361*j,108),name,fill="white",font=title_font(23))
    for i,(seg,index,outputs,gap,lo,hi,converged) in enumerate(arr):
        ct = volume(lo,hi)
        p,q = [x-128*lo for x in outputs]
        origin = q[gap].mean(0)
        z = round(origin[2])
        u,v = surface(ct,p), surface(ct,q)
        span = np.percentile(np.r_[u.ravel(),v.ravel()],[1,99])
        if span[1]<=span[0]: raise ValueError("Empty CT range")
        print(seg,index,converged,"z",z+lo[2]*128, "render",span)
        before = v.copy()
        before[dense(np.repeat(gap[:,:,None].astype(float),3,axis=-1))[:,:,0]>0] = 0
        row = 154+318*i
        for j,raw in enumerate((before,u,v)):
            frame = stretch(raw,span)
            scale = min(337/frame.width,246/frame.height)
            frame = frame.resize((round(scale*frame.width),round(scale*frame.height)))
            x = 24+361*j
            y = row+(246-frame.height)//2
            canvas.paste(frame,(x,y))
            draw.line((x+8,y+frame.height-9,x+8+surface_bar(p if j==1 else q,frame.size),y+frame.height-9),fill="white",width=4)
        paths = [trace(a,z) for a in (p,q)]
        low = np.floor(np.vstack(paths).min(0)).astype(int)-26
        high = np.ceil(np.vstack(paths).max(0)).astype(int)+26
        low=np.maximum(low,0)
        high=np.minimum(high,ct.shape[:0:-1])
        xy = ct[z,low[1]:high[1],low[0]:high[0]]
        frame = stretch(xy,np.percentile(xy,[1,99]))
        scale = min(337/frame.width,246/frame.height)
        frame = frame.resize((round(scale*frame.width),round(scale*frame.height)))
        x = 24+361*3
        y = row+(246-frame.height)//2
        canvas.paste(frame,(x,y))
        for line,color,width in zip(paths,('#ef9147','#51eff5'),(4,2)):
            draw.line([tuple(xy) for xy in ((line-low+0.5)*np.array(frame.size)/xy.shape[::-1]+[x-0.5,y-0.5])],fill=color,width=width)
        draw.line((x+8,y+frame.height-9,x+8+frame.width/xy.shape[1]*500/8.64,y+frame.height-9),fill="white",width=4)
        text = f'{seg}    /    hole {index}    /    {gap.sum()} proposed vertices    /    XY at z = {z+lo[2]*128}'
        draw.text((24,row+252),text,font=title_font(20),fill="#bbccdc")
        draw.line((24,row+293,1446,row+293),fill="#2f4356")
    draw.text((24,1113),"Orange   VC3D loss (independent solver)          Cyan   Adaptive plate",fill="#e1e8ec",font=title_font(19))
    draw.text((24,1146),"Source   Vesuvius Challenge open data, CC BY-NC 4.0. Derived CT samples and overlays. Inspect manually before use.",fill="#a9bdcd",font=title_font(19))
    canvas.save('ct_examples.png')


if __name__=='__main__':
    arr=[prepare(*a) for a in EXAMPLES]
    keys=sorted(set(key(x) for a in arr for x in blocks(a[4],a[5])))
    print(len(keys),"chunks",flush=True)
    if len(keys)>46: raise ValueError('Exceeds demo budget')
    index=Path("ct_hashes.json")
    expected=json.loads(index.read_text()) if index.exists() else {}
    hashes={}
    render(arr)
    assert len(hashes)==len(keys)
    if expected: assert expected==hashes
    else: index.write_text(json.dumps(hashes,indent=2)+'\n')
