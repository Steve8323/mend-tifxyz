"""Review enclosed tifxyz gap proposals. Export only explicit IDs in a fresh folder."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from mend import components,read_mesh,propose,check
from curvature import proposal

FILES=['meta.json','x.tif','y.tif','z.tif']

def screen(known,gap,y):
    y=y.astype(np.float32)
    stats=check(known,gap,y)
    if not np.isfinite(list(stats.values())).all() or not stats["step_vox"]>0:
        raise ValueError("degenerate spacing")
    passed=bool(np.isfinite(y).all() and (y>=0).all() and stats['min_step_ratio']>=.82
                and stats['max_step_ratio']<=1.18 and stats['min_dot']>=.75)
    return passed,stats

def inspect(src,method="adaptive"):
    if method not in ("adaptive","third"):raise ValueError("Unknown solver")
    if sorted(p.name for p in src.iterdir())!=FILES:
        raise ValueError("Expected plain tifxyz. Auxiliary channels require manual review.")
    for plane in FILES[1:]:
        with Image.open(src/plane) as f:
            if f.n_frames!=1 or f.width*f.height>4000000:
                raise ValueError("Expected a single plane up to 4 million vertices")
    x,valid,meta=read_mesh(src)
    if meta.get("type")!="seg" or meta.get("format")!="tifxyz" or not valid.any():
        raise ValueError("Invalid or empty tifxyz segment")
    scale=np.asarray(meta["scale"],float)
    if scale.shape!=(2,) or not np.all(np.isfinite(scale)&(scale>0)):
        raise ValueError("Invalid UV scale")
    identity=hashlib.sha256()
    for name in FILES:
        identity.update(hashlib.sha256((src/name).read_bytes()).digest())
    records=[]
    proposals={}
    for number,(box,mask) in enumerate(components(valid),1):
        row=dict(id=number,row=box[0].start,col=box[1].start,cells=int(mask.sum()))
        records.append(row)
        if mask.sum()>128 or max(mask.shape)>32:
            row["status"]="large"
            continue
        roi=tuple(slice(u.start-2,u.stop+2) for u in box)
        gap=np.pad(mask,2)
        if any(a.start<0 for a in roi) or not np.array_equal(~valid[roi],gap):
            row['status']="incomplete collar"
            continue
        try:
            known=x[roi].astype(float)
            a,_,_=propose(known,gap)
            b,_,_=proposal(known,gap)
            y=(a if method=="adaptive" else b).astype(np.float32)
            if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(y).all():
                raise ValueError("non-finite")
            passed,stats=screen(known,gap,y)
        except (ValueError,np.linalg.LinAlgError,ArithmeticError):
            row['status']="degenerate collar"
            continue
        row.update(stats)
        row["max_solver_gap_steps"]=float(np.max(np.linalg.norm(a-b,axis=1))/stats['step_vox'])
        if not passed:
            row['status']="geometry rejection"
            continue
        row['status']="review"
        proposals[number]=(roi,gap,y)
    report=dict(method=method,source=identity.hexdigest(),valid=int(valid.sum()),holes=records)
    return report,proposals,x,valid,meta

def export(src,dst,review,ids):
    if dst.suffix!='.tifxyz' or dst.exists() or dst.is_symlink():
        raise ValueError("Choose a fresh .tifxyz directory")
    if src.resolve() in dst.resolve().parents:
        raise ValueError("Output cannot be inside the input")
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("Select each reviewed ID once")
    previous=json.loads(review.read_text())
    report,proposals,x,valid,meta=inspect(src,previous["method"])
    if previous!=report: raise ValueError("Input or solver changed. Inspect again.")
    if not set(ids)<=set(proposals):raise ValueError("Unknown or rejected ID")
    out=x.copy()
    made=np.zeros_like(valid)
    for k in ids:
        roi,gap,y=proposals[k]
        out[roi][gap]=y
        made[roi][gap]=True
    keep=out[valid|made]
    # Do not propagate stale mesh area or fitting history.
    metadata=dict(type="seg",format="tifxyz",scale=meta['scale'],uuid=dst.stem,
                  bbox=[keep.min(0).tolist(),keep.max(0).tolist()])
    if np.any(valid&made) or not np.array_equal(x[~made].view('u4'),out[~made].view('u4')):
        raise ValueError("Input preservation failed")
    with TemporaryDirectory(dir=dst.parent) as name:
        stage=Path(name)
        for j,axis in enumerate('xyz'):
            Image.fromarray(out[:,:,j]).save(stage/(axis+'.tif'))
        (stage/'meta.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
        decoded,seen,back=read_mesh(stage)
        if (back!=metadata or not np.array_equal(decoded.view('u4'),out.view('u4'))
                or not np.array_equal(seen,valid|made)):
            raise ValueError("Round trip failed")
        dst.mkdir()
        for path in stage.iterdir():
            path.rename(dst/path.name)
    return dict(source=report['source'],method=report['method'],written=ids,
                valid_before=int(valid.sum()),added=int(made.sum()),all_unchanged=bool(
                np.array_equal(decoded[~made].view('u4'),x[~made].view('u4'))))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    cmd=ap.add_subparsers(required=True,dest='cmd')
    s=cmd.add_parser('inspect')
    s.add_argument('source',type=Path)
    s.add_argument('review',type=Path)
    s.add_argument('--method',choices=['adaptive','third'],default='adaptive',
                   help='Adaptive is recommended. Third order is experimental and regressed on new surfaces.')
    t=cmd.add_parser('export')
    t.add_argument('source',type=Path)
    t.add_argument('review',type=Path)
    t.add_argument('destination',type=Path)
    t.add_argument('--ids',nargs='+',required=True,type=int)
    args=ap.parse_args()
    if args.cmd=='inspect':
        if args.source.resolve() in args.review.resolve().parents:
            raise ValueError("Keep the review outside the mesh")
        report,proposals,*_=inspect(args.source,args.method)
        with args.review.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
        print("Eligible IDs for CT inspection",sorted(proposals))
    else:
        print(json.dumps(export(args.source,args.destination,args.review,args.ids)))
