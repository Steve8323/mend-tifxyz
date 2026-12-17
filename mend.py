"""Conservative completion of small, enclosed gaps in float32 tifxyz meshes."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.linalg import spsolve

SQUARE = np.ones((3, 3), bool)


def read_mesh(path):
    layers = []
    for name in "xyz":
        with Image.open(path / f"{name}.tif") as im:
            if im.mode != "F":
                raise ValueError("Expected 32-bit float coordinate TIFFs")
            layers.append(np.asarray(im))
    xyz = np.stack(layers, axis=-1)
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite coordinates")
    meta = json.loads((path / "meta.json").read_text())
    valid = (xyz != -1).all(axis=-1)
    if not np.all(valid | (xyz == -1).all(axis=-1)):
        raise ValueError("Inconsistent invalid-coordinate sentinel")
    return xyz, valid, meta


def components(valid):
    """Yield disjoint interior components, never crossing exterior corners."""
    labels, _ = nd.label(nd.binary_fill_holes(valid, SQUARE) & ~valid, SQUARE)
    for i, box in enumerate(nd.find_objects(labels), 1):
        yield box, labels[box] == i


def stencil(shape):
    a = np.arange(np.prod(shape)).reshape(shape)
    # Lines of three vertices followed by one stencil per quadrilateral.
    rows = np.stack([a[:, :-2], a[:, 1:-1], a[:, 2:]], -1).reshape(-1, 3)
    cols = np.stack([a[:-2], a[1:-1], a[2:]], -1).reshape(-1, 3)
    cells = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]], -1).reshape(-1, 4)
    return rows, cols, cells


def local_scale(xyz, gap):
    lengths = []
    for axis in (0, 1):
        missing = np.take(gap, range(gap.shape[axis]-1), axis) | np.take(gap, range(1, gap.shape[axis]), axis)
        lengths.extend(np.linalg.norm(np.diff(xyz, axis=axis)[~missing], axis=-1))
    return float(np.median(lengths))


def bend(xyz, gap, adaptive=True):
    """Fit a plate with direction-dependent bending costs inferred from its collar."""
    pts = np.asarray(xyz, float).reshape(-1, 3).copy()
    h = gap.ravel()
    pts[h] = 0.0
    rows, cols, cells = stencil(gap.shape)
    d2 = np.array([1., -2., 1.])
    scale = local_scale(xyz, gap)
    if scale <= 0:
        raise ValueError("Degenerate collar")
    weights = [1., 1.]
    if adaptive:
        rough = []
        for ids in (rows, cols):
            known = ids[~h[ids].any(axis=1)]
            curv = np.einsum('nij,i->nj', pts[known], d2)
            rough.append(np.median(np.linalg.norm(curv, axis=1)) + 0.01*scale)
        ratio = np.clip(rough[1]/rough[0], 0.125, 8.)
        weights = [ratio**0.5, ratio**-0.5]
    matrices = []
    for ids, coeff in [(rows, weights[0]*d2), (cols, weights[1]*d2),
                       (cells, np.sqrt(2.)*np.array([1.,-1.,-1.,1.]))]:
        ids = ids[h[ids].any(axis=1)]
        n, k = ids.shape
        matrices.append(sp.csr_matrix((np.tile(coeff, n), ids.ravel(),
                                       np.arange(n+1)*k), shape=(n, len(h))))
    D = sp.vstack(matrices, format="csr")
    A = D[:, h]
    return spsolve(A.T@A, -A.T@(D@pts)).reshape(-1, 3)


def check(xyz, gap, solution):
    """Reject entire components with extreme edge lengths or local inversions."""
    points = xyz.astype(float)
    points[gap] = solution
    step = local_scale(points, gap)
    ratios = []
    for axis in (0, 1):
        touch = np.take(gap, range(gap.shape[axis]-1), axis) | np.take(gap, range(1, gap.shape[axis]), axis)
        ratios.extend(np.linalg.norm(np.diff(points, axis=axis)[touch], axis=-1)/step)
    cells = stencil(gap.shape)[2]
    a,b,c,d = points.reshape(-1,3)[cells].transpose(1,0,2)
    na, nb = np.cross(b-a,c-a), np.cross(c-d,b-d)
    normals = np.stack([na, nb], axis=1)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals /= np.maximum(norms, 1e-10)
    affected = gap.ravel()[cells].any(1)
    iso = np.sum(normals[:,0]*normals[:,1], axis=-1)[affected]
    shape = tuple(n-1 for n in gap.shape)
    face = normals.reshape(*shape,2,3)
    # Also guard the two triangles on either side of a shared edge.
    for axis in (0, 1):
        adj = np.take(face, range(shape[axis]-1), axis)[:,:,1]
        nxt = np.take(face, range(1,shape[axis]), axis)[:,:,0]
        hit = (np.take(affected.reshape(shape),range(shape[axis]-1),axis) |
               np.take(affected.reshape(shape),range(1,shape[axis]),axis))
        iso = np.r_[iso, (adj*nxt).sum(-1)[hit]]
    return {"step_vox": step, "min_step_ratio": float(min(ratios)),
            "max_step_ratio": float(max(ratios)), "min_dot": float(iso.min())}


def propose(xyz, gap):
    result = bend(xyz, gap)
    stats = check(xyz, gap, result)
    passed = (stats["min_step_ratio"] >= 0.82 and stats["max_step_ratio"] <= 1.18
              and stats["min_dot"] >= 0.75 and np.isfinite(result).all() and (result >= 0).all())
    return result, stats, bool(passed)


def mend(xyz, valid, max_cells=128):
    report, out = [], xyz.copy()
    made = np.zeros(valid.shape, bool)
    for i,(box, mask) in enumerate(components(valid), 1):
        state = {"id": i, "row": box[0].start, "col": box[1].start, "cells": int(mask.sum())}
        report.append(state)
        if mask.sum()>max_cells or max(mask.shape)>32:
            state["status"]="large"
            continue
        roi = tuple(slice(s.start-2,s.stop+2) for s in box)
        gap = np.pad(mask, 2)
        if (any(u.start<0 for u in roi) or valid[roi].shape != gap.shape
                or not np.array_equal(~valid[roi], gap)):
            state["status"]="incomplete collar"
            continue
        result, stats, passed = propose(xyz[roi], gap)
        state.update(stats)
        state["status"]="proposed" if passed else "geometry rejection"
        if passed:
            out[roi][gap] = result
            made[roi][gap] = True
    assert np.array_equal(xyz[~made], out[~made])
    return out, made, report


def write(src, dst, max_cells=128):
    if dst.exists():
        raise FileExistsError(dst)
    if any(p.name not in ("meta.json","x.tif","y.tif","z.tif") for p in src.iterdir()):
        raise ValueError("Only plain tifxyz supported. Check mask and auxiliary channels before use.")
    xyz, valid, meta = read_mesh(src)
    out, made, report = mend(xyz, valid, max_cells)
    keep = out[valid|made]
    if not keep.size:
        raise ValueError("No valid vertices")
    meta["uuid"] = dst.name.removesuffix(".tifxyz")
    meta["bbox"] = [keep.min(axis=0).tolist(), keep.max(axis=0).tolist()]
    dst.mkdir(parents=True)
    for i,name in enumerate("xyz"):
        Image.fromarray(out[:,:,i]).save(dst / f"{name}.tif")
    (dst / "meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    Image.fromarray(255*made.astype('uint8')).save(dst / "proposals.png")
    (dst / "proposals.json").write_text(json.dumps(report,indent=2)+"\n")
    verify, seen, _ = read_mesh(dst)
    assert np.array_equal(verify.view(np.uint32),out.view(np.uint32))
    assert np.array_equal(seen,valid|made)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--max-cells",type=int,default=128)
    args = parser.parse_args()
    stats = write(args.source, args.destination, args.max_cells)
    print(f'{sum(r["cells"] for r in stats if r["status"]=="proposed")} vertices proposed. Inspect in CT before use.')
