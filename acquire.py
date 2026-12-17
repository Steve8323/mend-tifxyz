"""Fetch one verified mesh at a time. Save small test patches, never the scans."""
import io, json, hashlib, sys, time, tempfile
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
import numpy as np
from PIL import Image
from mend import read_mesh, components
ROOT = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def download(key,size,digest):
    for n in range(3):
        try:
            with urlopen(ROOT+key, timeout=15) as r:
                data=r.read(size+1)
            if len(data)!=size: raise ValueError((key,len(data),size))
            sha=hashlib.sha256(data).hexdigest()
            if digest and sha!=digest:raise ValueError('Input changed: '+key)
            return data,sha
        except URLError:
            if n==2:raise
            time.sleep(1)
def cases(xyz,ok,shapes,rng,n):
    used=np.zeros_like(ok)
    count=0
    for attempt in range(1200):
        if count>=n:break
        gap=np.pad(shapes[rng.integers(len(shapes))],2)
        r,c=rng.integers(np.array(ok.shape)-gap.shape+1)
        roi=(slice(r,r+gap.shape[0]),slice(c,c+gap.shape[1]))
        if used[roi].any() or not ok[roi].all(): continue
        used[roi]=True
        count+=1
        yield xyz[roi].copy(),gap,int(r),int(c)
def save(out,key,records):
    params={}
    for n,(x,gap,r,c) in enumerate(records):
        params[f'x{n}']=x
        params[f'm{n}']=gap
        params[f'r{n}']=[r,c]
    np.savez_compressed(out/(key+'.npz'),**params)
def load(out,key):
    with np.load(Path(out)/(key+'.npz'),allow_pickle=False) as f:
        for n in range(len(f.files)//3):
            r,c=f[f'r{n}']
            yield f[f'x{n}'],f[f'm{n}'],int(r),int(c)
def main(out,pin=True):
    cohort=json.loads(Path('cohort.json').read_text())
    specs=json.loads(Path('sizes.json').read_text())
    digest=json.loads(Path('inputs.json').read_text()) if pin else {}
    out.mkdir(exist_ok=True,parents=True)
    refs=sorted(p for p in cohort['development'] if p.startswith('PHerc1447/'))
    test=sorted(cohort['confirmation'])
    assert len(refs)==18 and len(test)==11 and sum(specs.values())==18724982
    shapes=[]
    rng=np.random.default_rng(16122027)
    natural={'20250702235910':5,'20250703025628':3,'20250703034159':16}
    record={}
    for p in refs+test:
        name=Path(p).name[:14]
        print(name,flush=True)
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            for file in ('meta.json','x.tif','y.tif','z.tif'):
                key=p+'/'+file
                d,sha=download(key,specs[key],digest[key] if pin else None)
                (folder/file).write_bytes(d)
                record[key]=sha
            xyz,ok,meta=read_mesh(folder)
            if p in refs:
                for i,(box,m) in enumerate(components(ok),1):
                    if 4<=m.sum()<=128 and max(m.shape)<=32: shapes.append(m)
                    if name in natural and natural[name]==i:
                        r,c=(s.start-2 for s in box)
                        g=np.pad(m,2)
                        v=xyz[r:r+g.shape[0],c:c+g.shape[1]]
                        assert np.array_equal(v[:,:,0]==-1,g)
                        save(out,'natural-'+name,[(v,g,r,c)])
            else:
                save(out,'test-'+name,cases(xyz,ok,shapes,rng,24))
                geom=[np.ones((h,w),bool) for h,w in [(3,3),(2,8),(6,4),(7,7),(9,6),(3,12),(1,12),(8,1),(8,10)]]
                save(out,'stress-'+name,cases(xyz,ok,geom,np.random.default_rng(int(name)+317),12))
            if p in refs:
                # Preserve at most 12 tiny, known samples per patch as development material.
                geom=[np.ones((h,w),bool) for h,w in [(3,3),(4,5),(2,8),(6,4),(3,12),(6,6)]]
                save(out,'dev-'+name,cases(xyz,ok,geom,np.random.default_rng(int(name)+103),12))
            (out/'download.json').write_text(json.dumps(record,indent=2)+'\n')
    assert set(record)==set(specs)
    if pin:assert digest==record
    print('Done',len(shapes),'masks',len(record),'inputs',sum(specs.values()),'bytes')
if __name__=='__main__':
    main(Path(sys.argv[1]),len(sys.argv)==2)
