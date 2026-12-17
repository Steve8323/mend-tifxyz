"""Reproduce the third-order weight screen on the PHerc. 1447 development crops."""
import json,sys
from pathlib import Path
import numpy as np
from acquire import load
from curvature import third_order
from mend import local_scale

if __name__=='__main__':
    root=Path(sys.argv[1])
    grid=[0,.025,.1,.5,1,3,30]
    err=[]
    for seg in sorted(json.loads(Path('cohort.json').read_text())['development']):
        if not seg.startswith('PHerc1447/'):continue
        for raw,g,_,_ in load(root,'dev-'+Path(seg).name[:14]):
            x=raw.astype(float)
            y=x[g].copy()
            x[g]=-1
            pred=np.asarray([third_order(x,g,k) for k in grid])
            err.append(np.linalg.norm(pred-y,axis=-1)/local_scale(x,g))
    z=np.concatenate(err,1)
    scores=[dict(weight=k,vertices=z.shape[1],mean=float(v.mean()),p95=float(np.percentile(v,95))) for k,v in zip(grid,z)]
    Path('development.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(scores[0],scores[-1])
