"""Review native axial sections with alternative candidate traces. No CT writes."""
import sys, json, base64, io, hashlib, time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError
import numpy as np
from PIL import Image
from ct_demo import EXAMPLES,prepare,trace,key,dense,VOLUME
from acquire import ROOT
from curvature import proposal
def fetch(name,first,last):
    req=Request(ROOT+name,headers={'Range':f'bytes={first}-{last}'})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=10) as reply:
                if reply.status!=206 or reply.headers.get("Content-Range")!=f"bytes {first}-{last}/2097152":
                    raise ValueError("Unexpected CT byte range")
                d=reply.read(last-first+2)
            if len(d)!=last-first+1:raise ValueError("Short read")
            return d
        except URLError:
            if attempt==2:raise
            time.sleep(1)
def plane(lo,hi,z,hashes):
    i,j=lo//128
    x,y=(hi-1)//128
    start=(z%128)*16384
    ct=np.empty((128*(y-j+1),128*(x-i+1)),np.uint8)
    for a in range(i,x+1):
        for b in range(j,y+1):
            name=key((a,b,z//128))
            data=fetch(name,start,start+16383)
            hashes[name+f'@{start}']=hashlib.sha256(data).hexdigest()
            ct[128*(b-j):128*(b-j+1),128*(a-i):128*(a-i+1)]=np.frombuffer(data,np.uint8).reshape(128,128)
    l=lo-[128*i,128*j]
    h=hi-[128*i,128*j]
    return ct[l[1]:h[1],l[0]:h[0]]
def make(root,seg,i,hashes):
    _,_,points,gap,*_=prepare(seg,i)
    x=points[-1].copy()
    x[gap]=-1
    y,stats,ok=proposal(x,gap)
    if not ok:raise ValueError('Rejected proposal')
    x[gap]=y.astype(np.float32)
    points.append(x)
    center=round(x[gap,2].mean())
    out=[]
    for z in [center-20,center,center+20]:
        paths=np.stack([trace(grid,z) for grid in points])
        lo=np.floor(paths.min((0,1))).astype(int)-32
        hi=np.ceil(paths.max((0,1))).astype(int)+33
        ct=plane(lo,hi,z,hashes)
        l,h=np.percentile(ct,[1,99])
        img=Image.fromarray(np.clip((ct.astype(float)-l)*255/(h-l),0,255).astype(np.uint8))
        im=io.BytesIO()
        img.save(im,format="PNG")
        data=base64.b64encode(im.getvalue()).decode('ascii')
        lines=[(p-lo+.5).round(3).tolist() for p in paths]
        out.append(dict(z=z,w=img.width,h=img.height,lines=lines,image=data))
    return dict(seg=seg,hole=i,n=int(gap.sum()),sections=out)
if __name__=='__main__':
    hashes={}
    root=Path(sys.argv[1])
    with urlopen(ROOT+VOLUME+'.zarray',timeout=10) as response:
        md=response.read(4096)
    zinfo=json.loads(md)
    assert zinfo['compressor'] is None and zinfo['chunks']==[128]*3 and zinfo['order']=='C' and zinfo['dtype']=='|u1'
    hashes[VOLUME+'.zarray']=hashlib.sha256(md).hexdigest()
    entries=[make(root,seg,i,hashes) for seg,i in EXAMPLES]
    manifest=Path('ranges.json')
    if manifest.exists():
        if json.loads(manifest.read_text())!=hashes:raise ValueError('CT range digest mismatch')
    else: manifest.write_text(json.dumps(hashes,indent=2)+'\n')
    print('Native section blocks',len(hashes)-1,'bytes',(len(hashes)-1)*16384)
    (root/'views.json').write_text(json.dumps(entries,separators=(',',':')))
    (root/'sections.html').write_text(Path('sections.template').read_text().replace('__DATA__',(root/'views.json').read_text()))
