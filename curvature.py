"""Experimental collar-based regularizer for small, interior tifxyz gaps."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from mend import check, local_scale, stencil

def third_order(xyz,gap,weight=30.):
    """Combine a thin plate with third-order differences. Return proposed XYZ only."""
    if not 0<gap.sum()<=128: raise ValueError("Expected 1..128 unknowns")
    if min(gap.shape)<5 or not np.array_equal(gap,np.pad(gap[2:-2,2:-2],2)):
        raise ValueError("Missing two-cell collar")
    scale=local_scale(xyz,gap)
    if not scale>0: raise ValueError("Degenerate spacing")
    h=gap.ravel()
    origin=xyz[~gap].mean(0,dtype=float)
    p=(xyz.reshape(-1,3)-origin)/scale
    p[h]=0
    rough=[]
    for ids in stencil(gap.shape)[:2]:
        known=ids[~h[ids].any(1)]
        v=np.diff(p[known],2,axis=1)[:,0]
        rough.append(np.median(np.linalg.norm(v,axis=1))+.01)
    ratio=np.clip(rough[1]/rough[0],1/8,8.)
    grid=np.arange(gap.size).reshape(gap.shape)
    co={1:[1],2:[-1,1],3:[1,-2,1],4:[-1,3,-3,1]}
    mapping=h.cumsum()-1
    n=int(h.sum())
    lhs=np.zeros((n,n))
    rhs=np.zeros((n,3))
    terms=[(1,3,ratio),(3,1,1/ratio),(2,2,2),
           (1,4,weight*ratio**1.5),(4,1,weight*ratio**-1.5),
           (2,3,3*weight*ratio**.5),(3,2,3*weight*ratio**-.5)]
    for a,b,c in terms:
        ids=sliding_window_view(grid,(a,b)).reshape(-1,a*b)
        ids=ids[h[ids].any(1)]
        coeff=np.outer(co[a],co[b]).ravel()
        row=np.zeros((len(ids),n))
        i,j=np.nonzero(h[ids])
        row[i,mapping[ids[i,j]]]=coeff[j]
        target=-(p[ids]*coeff[None,:,None]).sum(1)
        lhs+=c*(row.T@row)
        rhs+=c*(row.T@target)
    return np.linalg.solve(lhs,rhs)*scale+origin

def proposal(xyz,gap):
    points=third_order(xyz,gap)
    stats=check(xyz,gap,points)
    safe=bool(stats["min_step_ratio"]>=.82 and stats["max_step_ratio"]<=1.18
              and stats["min_dot"]>=.75 and np.isfinite(points).all() and (points>=0).all())
    return points,stats,safe
