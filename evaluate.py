"""Run from the package directory with a fresh Python 3.12 environment."""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pyceres
from acquire import load
from ceres_check import solve
from compare import analyze
from curvature import proposal

def verify():
    for man in ('freeze.sha256','extension.sha256'):
        for line in Path(man).read_text().splitlines():
            sha,name=line.split()
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha: raise RuntimeError(name)
def run(root,group):
    cohort=json.loads(Path('cohort.json').read_text())
    rows=[]
    start=time.monotonic()
    for path in sorted(cohort['confirmation']):
        name=Path(path).name[:14]
        for raw,gap,r,c in load(root,group+'-'+name):
            x=raw.astype(float)
            target=x[gap].copy()
            x[gap]=-1
            mv,ok,converged,stats=analyze(x,gap)
            s=stats["step_vox"]
            a,_,ag=proposal(x,gap)
            mv.update(third=a,ceres=solve(x,gap))
            dist={k:np.linalg.norm(p.astype(np.float32).astype(float)-target,axis=1)/s for k,p in mv.items()}
            for k in ('vc_energy','adaptive','plate'):
                dist['raw_'+k]=np.linalg.norm(mv[k]-target,axis=1)/s
            rows.append(dict(scroll=path.split('/')[0],mesh=name,roi=[r,c],cells=len(target),accepted=ok,
                          third_accepted=ag,vc_converged=converged,dist=dist,**stats))
        print(group,name,len(rows),round(time.monotonic()-start,2),flush=True)
    return rows
def summary(rows):
    if not rows:return {}
    data={}
    for k in rows[0]['dist']:
        a=np.concatenate([r['dist'][k] for r in rows])
        data[k]=dict(mean=float(a.mean()),p95=float(np.percentile(a,95)),max=float(a.max()),
                     over_quarter=int(sum(a>.25)),adaptive_wins=int(sum(np.mean(r['dist']['adaptive'])<np.mean(r['dist'][k]) for r in rows)))
    return dict(holes=len(rows),vertices=len(a),methods=data)
def report(rows):
    tables={'all':summary(rows)}
    for key in ('accepted','third_accepted','vc_converged'):
        tables[key]=summary([r for r in rows if r[key]])
    tables['both']=summary([r for r in rows if r['accepted'] and r['third_accepted']])
    for scroll in sorted(set(r['scroll'] for r in rows)):
        tables[scroll]=summary([r for r in rows if r['scroll']==scroll])
    return tables
if __name__=='__main__':
    verify()
    root=Path(sys.argv[1])
    assert json.loads((root/'download.json').read_text())==json.loads(Path('inputs.json').read_text())
    out={'pyceres':pyceres.__version__,'ceres':pyceres.__ceres_version__}
    for group in ('test','stress'):
        rows=run(root,group)
        table=report(rows)
        print(group,table['all'],flush=True)
        out[group]=table
        with (root/(group+'-cases.json')).open('w') as f:
            json.dump(rows,f,default=lambda a:a.tolist(),allow_nan=False)
        Path('results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
