"""Controlled comparisons on masked public vertices. No parameter fitting."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from mend import read_mesh, components, local_scale, bend, propose, stencil, mend


def harmonic(xyz,gap):
    pts = xyz.reshape(-1,3).astype(float)
    hidden = gap.ravel()
    pts[hidden] = 0
    cols = np.flatnonzero(hidden)[:,None]+np.array([-1,1,-gap.shape[1],gap.shape[1]])
    rows = np.arange(len(cols))
    D = sp.csr_matrix((np.ones(cols.size), (np.repeat(rows,4),cols.ravel())),shape=(len(cols),len(pts)))
    return spsolve(4*sp.eye(len(cols))-D[:,hidden],D@pts).reshape(-1,3)


def vc_objective(xyz,gap,initial):
    """Independent numerical comparison with VC3D's inpaintSurfaceHoles energy.

    scipy L-BFGS instead of Ceres. Distance and straightness residuals after
    nondegenerate harmonic initialization. Drop energy constants on fixed cells.
    """
    scale = local_scale(xyz,gap)
    grid = np.arange(gap.size).reshape(gap.shape)
    rows,cols,_ = stencil(gap.shape)
    triple = np.vstack([rows,cols])
    edges = np.vstack([np.stack([g[:,:-1].ravel(), g[:,1:].ravel()],1)
                       for g in (grid, grid.T)])
    h = gap.ravel()
    i,j,k = triple[h[triple].any(1)].T
    a,b = edges[h[edges].any(1)].T
    q = xyz.reshape(-1,3).astype(float)/scale
    def f(vec):
        q[h] = vec.reshape(-1,3)
        grad = np.zeros_like(q)
        delta = q[a]-q[b]
        length = np.maximum(np.linalg.norm(delta,axis=1),1e-14)
        error = np.maximum(length,1/length)-1
        de = (error*np.where(length<1,-1/length**2,1)/length)[:,None]*delta
        np.add.at(grad,a,de)
        np.add.at(grad,b,-de)
        p = q[j]-q[i]
        r = q[k]-q[j]
        lp = np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-14)
        lr = np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-14)
        p /= lp
        r /= lr
        cos = np.sum(p*r,axis=1,keepdims=True)
        dp = (cos-1)*(r-p*cos)/lp
        dr = (cos-1)*(p-r*cos)/lr
        np.add.at(grad,i,-dp)
        np.add.at(grad,j,dp-dr)
        np.add.at(grad,k,dr)
        return 0.5*(error@error+np.sum((cos-1)**2)),grad[h].ravel()
    sol = minimize(f, initial.ravel()/scale, jac=True, method='L-BFGS-B',
                   options={'maxiter':300,'ftol':1e-12,'gtol':1e-7})
    return sol.x.reshape(-1,3)*scale, bool(sol.success)


def bridge(xyz,gap):
    """Row chord and unit-index cubic Hermite based on adjacent edge slopes."""
    y,x = np.nonzero(gap)
    a,b = x.copy(), x.copy()
    while gap[y,a].any():
        a -= gap[y,a]
    while gap[y,b].any():
        b += gap[y,b]
    dt = (b-a)[:,None]
    t = (x-a)[:,None]/dt
    p,q = xyz[y,a],xyz[y,b]
    chord = p*(1-t)+q*t
    m,n = p-xyz[y,a-1],xyz[y,b+1]-q
    # A one-vertex island cannot give a tangent for an adjacent run.
    m[gap[y,a-1]] = ((q-p)/dt)[gap[y,a-1]]
    n[gap[y,b+1]] = ((q-p)/dt)[gap[y,b+1]]
    cubic = p+(q-p)*t*t*(3-2*t)+dt*t*(1-t)*((1-t)*m-t*n)
    return chord,cubic


def masks(templates):
    shapes = []
    for path in templates:
        _,ok,_ = read_mesh(path)
        for _,mask in components(ok):
            if 4<=mask.sum()<=128 and max(mask.shape)<=32:
                shapes.append(mask)
    return shapes


def analyze(xyz,gap):
    candidate,stats,passed = propose(xyz,gap)
    harm = harmonic(xyz,gap)
    vc,converged = vc_objective(xyz,gap,harm)
    chord,cubic = bridge(xyz,gap)
    estimates = dict(row_linear=chord, row_cubic=cubic, harmonic=harm, vc_energy=vc,
                     plate=bend(xyz,gap,False), adaptive=candidate)
    return estimates, passed, converged, stats


def benchmark(directory, confirmation=False, n=24):
    rng = np.random.default_rng(16122027 if confirmation else 16122026)
    templates = sorted(directory/p for p in json.loads(Path('cohort.json').read_text())['development'] if p.startswith('PHerc1447/'))
    shapes = masks(templates)
    report = []
    cohort = json.loads(Path("cohort.json").read_text())
    members = cohort["confirmation" if confirmation else "development"]
    for scroll in sorted({s.split('/')[0] for s in members}):
        for path in sorted(directory/p for p in members if p.startswith(scroll+'/')):
            xyz,valid,_ = read_mesh(path)
            used = np.zeros_like(valid)
            done = 0
            for _ in range(1200):
                if done==n: break
                gap = np.pad(shapes[rng.integers(len(shapes))],2)
                r,c = rng.integers(np.array(valid.shape)-gap.shape+1)
                box = (slice(r,r+gap.shape[0]), slice(c,c+gap.shape[1]))
                if not valid[box].all() or used[box].any(): continue
                used[box] = True
                x = xyz[box].astype(float)
                truth = x[gap].copy()
                x[gap] = -1
                estimates, passed, converged, stats = analyze(x,gap)
                errors = {k:np.linalg.norm(v-truth,axis=1).tolist() for k,v in estimates.items()}
                report.append(dict(scroll=scroll, mesh=path.name[:14], roi=[int(r),int(c)],
                                   accepted=passed, vc_converged=converged, cells=len(truth),
                                   distances=errors, **stats))
                done += 1
            print(path.name[:14],done,flush=True)
    return report


def summarize(report):
    out = {}
    for name in sorted(set(r['scroll'] for r in report)) + ['pooled']:
        group = [r for r in report if name=='pooled' or r['scroll']==name]
        results = {}
        for choose in ('all','accepted','vc_converged'):
            g = [r for r in group if choose=='all' or r[choose]]
            methods = {}
            for k in g[0]['distances']:
                d = np.concatenate([a['distances'][k] for a in g])
                z = np.concatenate([np.array(a['distances'][k])/a['step_vox'] for a in g])
                methods[k] = dict(mean_vox=float(d.mean()), p95_vox=float(np.percentile(d,95)),
                                  mean_fraction_step=float(z.mean()),p95_fraction_step=float(np.percentile(z,95)),
                                  beyond_quarter_step=int(sum(z>.25)))
            results[choose] = dict(holes=len(g), vertices=len(d), methods=methods)
        out[name] = results
    return out


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation",action="store_true")
    confirmation = parser.parse_args().confirmation
    results = benchmark(Path('cache'),confirmation)
    suffix = '-confirmation' if confirmation else ""
    for name, value in [('scores',summarize(results)), ('cases',results)]:
        Path(name+suffix+'.json').write_text(json.dumps(value,indent=2)+'\n')
