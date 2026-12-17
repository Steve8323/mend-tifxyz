"""Independent write-precision gate and weighting checks on the benchmark ledgers."""
import json,sys
from pathlib import Path
import numpy as np
from acquire import load
from curvature import third_order
from mend import bend,local_scale
from repair import screen

def weighted(rows):
    def dist(method):return [np.mean(r['dist'][method]) for r in rows]
    a,b=dist('adaptive'),dist('third')
    size=[r['cells'] for r in rows]
    return dict(holes=len(rows),vertices=sum(size),
        third_better_holes=int(sum(np.less(b,a))),
        equal_hole_pct=float(100*(1-np.mean(b)/np.mean(a))),
        equal_vertex_pct=float(100*(1-np.average(b,weights=size)/np.average(a,weights=size))))

def audit(root,group):
    rows=json.loads((root/(group+'-cases.json')).read_text())
    idx=0
    changes=[]
    for q in sorted(json.loads(Path('cohort.json').read_text())['confirmation']):
        mesh=Path(q).name[:14]
        for raw,gap,r,c in load(root,group+'-'+mesh):
            rec=rows[idx]
            assert mesh==rec['mesh'] and rec['roi']==[r,c]
            x=raw.astype(float)
            target=x[gap].copy()
            x[gap]=-1
            for name,flag,fn in [('adaptive','accepted',bend),('third','third_accepted',third_order)]:
                proposal=fn(x,gap).astype(np.float32)
                passed,_=screen(x,gap,proposal)
                err=np.linalg.norm(proposal.astype(float)-target,axis=1)/local_scale(x,gap)
                np.testing.assert_allclose(err,rec['dist'][name],rtol=1e-8,atol=1e-10)
                if passed!=rec[flag]:changes.append([idx,name,passed])
            idx+=1
    assert idx==len(rows)
    d=weighted(rows)
    d['decision_changes_fp32']=changes
    d['accepted_both']=weighted([r for r in rows if r['accepted'] and r['third_accepted']])
    d['leave_one_scroll_out']={}
    for s in sorted(set(r['scroll'] for r in rows)):
        d['leave_one_scroll_out'][s]=weighted([r for r in rows if r['scroll']!=s])['equal_vertex_pct']
    return d
if __name__=='__main__':
    out={k:audit(Path(sys.argv[1]),k) for k in ('test','stress')}
    Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
