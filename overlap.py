"""Count repeated hidden rows and repeated bounding rectangles between exercises."""
import sys,json
from pathlib import Path
import numpy as np
from acquire import load
from audit import weighted

def points(r,c,g):
    return {(int(i+r),int(j+c)) for i,j in zip(*np.nonzero(g))}

def overlap(root):
    boxes=0
    hidden=0
    repeated=0
    subset=[]
    idx=0
    rows=json.loads((root/'stress-cases.json').read_text())
    for m in sorted(json.loads(Path('cohort.json').read_text())['confirmation']):
        mesh=Path(m).name[:14]
        b=set()
        z=set()
        for _,g,r,c in load(root,'test-'+mesh):
            b.update(points(r,c,np.ones_like(g)))
            z.update(points(r,c,g))
        for _,g,r,c in load(root,'stress-'+mesh):
            q=rows[idx]
            assert q['mesh']==mesh and q['roi']==[r,c]
            idx+=1
            repeated_here=len(z&points(r,c,g))
            repeated+=repeated_here
            hidden+=int(bool(repeated_here))
            if b&points(r,c,np.ones_like(g)):
                boxes+=1
            else:
                subset.append(q)
    assert idx==len(rows)
    t=weighted(subset)
    for k in ('third','adaptive','plate','ceres'):
        vals=np.concatenate([q['dist'][k] for q in subset])
        t[k]=dict(mean=float(vals.mean()),p95=float(np.percentile(vals,95)))
    return dict(reused_vertices=repeated,affected_holes=hidden,intersecting_boxes=boxes,
        stress_excluding_all_intersecting_boxes=t)
if __name__=='__main__':
    d=overlap(Path(sys.argv[1]))
    Path('overlap.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
