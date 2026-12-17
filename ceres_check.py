"""Secondary comparator. Ceres solver with analytical Jacobians for VC3D's energy."""
from pathlib import Path
import json
import math
import numpy as np
import pyceres as cs

from mend import read_mesh, propose, local_scale, stencil
from compare import harmonic, masks


class Inpaint(cs.CostFunction):
    """One residual block for the ROI, with XYZ parameters for missing cells only."""

    def __init__(self,xyz,gap,unit):
        super().__init__()
        self.unit = unit
        self.x = xyz.reshape(-1,3).copy()
        self.hidden = gap.ravel()
        self.index = np.full(gap.size,-1,int)
        self.index[self.hidden] = np.arange(gap.sum())
        grid = np.arange(gap.size).reshape(gap.shape)
        rows,cols,_ = stencil(gap.shape)
        self.edges = np.vstack([np.stack([g[:,:-1].ravel(), g[:,1:].ravel()],1)
                                for g in (grid, grid.T)])
        self.triples = np.vstack([rows,cols])
        self.ne = len(self.edges)
        self.nr = self.ne+len(self.triples)
        self.nv = int(gap.sum())
        self.set_num_residuals(self.nr)
        self.set_parameter_block_sizes([self.nv*3])

    def Evaluate(self,params,residual,jac):
        x = self.x
        x[self.hidden] = params[0].reshape(-1,3)
        a,b = self.edges.T
        i,j,k = self.triples.T
        d = x[a]-x[b]
        length = np.linalg.norm(d,axis=1)
        if not (length>1e-12).all():
            return False
        residual[:self.ne]=np.maximum(length/self.unit,self.unit/length)-1
        p,q = x[j]-x[i],x[k]-x[j]
        pp = (p*p).sum(1)
        qq = (q*q).sum(1)
        den = np.sqrt(pp*qq)
        cosine = (p*q).sum(1)/den
        residual[self.ne:] = 1-cosine
        if jac is not None:
            J = jac[0].reshape(self.nr,self.nv,3)
            J.fill(0.)
            de = d*np.where(length<self.unit,-self.unit/length**3,1/(length*self.unit))[:,None]
            dp = (cosine/pp)[:,None]*p-q/den[:,None]
            dq = (cosine/qq)[:,None]*q-p/den[:,None]
            for ids,der,start in ((a,de,0),(b,-de,0),(i,-dp,self.ne),(j,dp-dq,self.ne),(k,dq,self.ne)):
                h = self.hidden[ids]
                J[np.flatnonzero(h)+start,self.index[ids[h]]] = der[h]
        return True


def solve(x,gap):
    # VC3D uses nth_element at N//2 (upper median for even N).
    d = []
    for a,h in [(x,gap),(x.transpose(1,0,2),gap.T)]:
        d.extend(np.linalg.norm(np.diff(a,axis=1)[~(h[:,1:]|h[:,:-1])],axis=-1))
    unit = float(sorted(d)[len(d)//2])
    xyz = x.astype(float)
    xyz[gap] = harmonic(x,gap)
    unknown = xyz[gap].ravel().copy()
    problem = cs.Problem()
    residual = Inpaint(xyz,gap,unit)
    problem.add_residual_block(residual,None,[unknown])
    options = cs.SolverOptions()
    options.linear_solver_type = cs.LinearSolverType.SPARSE_NORMAL_CHOLESKY
    options.max_num_iterations = 2000
    summary = cs.SolverSummary()
    cs.solve(options,problem,summary)
    if summary.termination_type != cs.TerminationType.CONVERGENCE:
        raise RuntimeError(summary.BriefReport())
    return unknown.reshape(-1,3).astype(np.float32).astype(float)


def replay():
    directory = Path('cache')
    cohort = json.loads(Path('cohort.json').read_text())
    cases = iter(json.loads(Path('cases-confirmation.json').read_text()))
    templates = sorted(directory/p for p in cohort["development"] if p.startswith("PHerc1447/"))
    shapes = masks(templates)
    rng = np.random.default_rng(16122027)
    for k in sorted(cohort["confirmation"]):
        path = directory/k
        xyz,valid,_ = read_mesh(path)
        used = np.zeros_like(valid)
        done = 0
        for _ in range(1200):
            if done==24: break
            gap = np.pad(shapes[rng.integers(len(shapes))],2)
            r,c = rng.integers(np.array(valid.shape)-gap.shape+1)
            box = (slice(r,r+gap.shape[0]),slice(c,c+gap.shape[1]))
            if not valid[box].all() or used[box].any(): continue
            used[box] = True
            x = xyz[box].astype(float)
            truth = x[gap].copy()
            x[gap] = -1
            case = next(cases)
            assert case["mesh"]==path.name[:14] and case["roi"]==[r,c] and case['cells']==gap.sum()
            predicted,_,accepted = propose(x,gap)
            assert accepted==case['accepted']
            np.testing.assert_allclose(np.linalg.norm(predicted-truth,axis=1),case["distances"]["adaptive"],rtol=1e-5,atol=1e-6)
            yield case, x, gap, truth, predicted.astype(np.float32).astype(float)
            done += 1
    assert next(cases,None) is None


def main():
    data=[]
    for case,x,gap,truth,pred in replay():
        baseline = solve(x,gap)
        data.append(dict(mesh=case['mesh'],scroll=case['scroll'],accepted=case['accepted'],
                         adaptive=np.linalg.norm(pred-truth,axis=1)/case['step_vox'],
                         ceres=np.linalg.norm(baseline-truth,axis=1)/case['step_vox']))
        if len(data)%24==0: print(len(data),case['mesh'],flush=True)
    out={"pyceres":cs.__version__,"ceres":cs.__ceres_version__}
    for s in ['all','accepted']+sorted(set(r['scroll'] for r in data)):
        group=[r for r in data if s=='all' or (s=='accepted' and r['accepted']) or r['scroll']==s]
        stats={"holes":len(group),"vertices":sum(len(r['ceres']) for r in group)}
        for method in ['adaptive','ceres']:
            values=np.concatenate([r[method] for r in group])
            stats[method]=dict(mean=float(values.mean()),p95=float(np.percentile(values,95)),
                beyond_quarter_step=int(sum(values>.25)),max=float(values.max()))
        stats["adaptive_lower_error_holes"]=sum(bool(r["adaptive"].mean()<r["ceres"].mean()) for r in group)
        out[s]=stats
    Path('ceres-results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=="__main__":
    main()
