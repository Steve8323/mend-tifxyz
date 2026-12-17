"""Offline invariants. Optional Ceres gradient check when pyceres is present."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image

from mend import bend, components, mend, read_mesh, write


def plane():
    r,c = np.indices((20,23))
    x = np.stack([100.+20*c,200.+20*r,300.+r+c/3],-1)
    gap = np.zeros(x.shape[:2],bool)
    gap[6:12,7:10] = True
    gap[8:10,10:13] = True
    return x.astype(np.float32),gap


class MeshTest(unittest.TestCase):
    def test_planar_reconstruction_and_input_independence(self):
        xyz,gap = plane()
        x=xyz.copy()
        x[gap]=-1
        expected=bend(x,gap)
        np.testing.assert_allclose(expected,xyz[gap],atol=0.0002)
        x[gap]=123456.
        np.testing.assert_array_equal(expected,bend(x,gap))

    def test_no_border_and_no_diagonal_leaks(self):
        x,gap=plane()
        gap[:6,:7]=True
        self.assertEqual(len(list(components(~gap))),0)
        x[gap]=-1
        np.testing.assert_array_equal(mend(x,~gap)[0],x)

    def test_abstain(self):
        x,gap=plane()
        x[gap]=-1
        out,flags,rows=mend(x,~gap,5)
        np.testing.assert_array_equal(x,out)
        self.assertEqual(rows[0]['status'],'large')
        x[8,13]+=1000
        out,flags,rows=mend(x,~gap)
        self.assertEqual(rows[0]['status'],'geometry rejection')
        self.assertFalse(flags.any())

    def test_incomplete_collar(self):
        x,gap=plane()
        gap[6,5]=True
        x[gap]=-1
        out,flags,rows=mend(x,~gap)
        self.assertFalse(flags.any())
        self.assertEqual([r['status'] for r in rows],['incomplete collar']*2)

    def test_roundtrip(self):
        xyz,gap=plane()
        xyz[gap]=-1
        with TemporaryDirectory() as folder:
            path=Path(folder)/'original.tifxyz'
            path.mkdir()
            for i,name in enumerate('xyz'):
                Image.fromarray(xyz[:,:,i]).save(path/f'{name}.tif')
            (path/'meta.json').write_text(json.dumps({'type':'seg','scale':[.05,.05],'format':'tifxyz'}))
            dest=Path(folder)/'test.tifxyz'
            write(path,dest)
            out,seen,meta=read_mesh(dest)
            self.assertTrue(seen.all())
            np.testing.assert_array_equal(out[~gap].view('uint32'),xyz[~gap].view('uint32'))
            self.assertEqual(meta['uuid'],'test')
            with self.assertRaises(FileExistsError):
                write(path,dest)
            (path/'mask.tif').touch()
            with self.assertRaises(ValueError):
                write(path,Path(folder)/'other.tifxyz')

    @unittest.skipUnless(importlib.util.find_spec('pyceres'),'optional pyceres missing')
    def test_ceres_jacobian(self):
        from ceres_check import Inpaint
        xyz,gap=plane()
        xyz=xyz[4:14,5:15].astype(float)
        gap=gap[4:14,5:15]
        x=xyz[gap].ravel()+np.random.default_rng(51).normal(size=3*gap.sum())
        cost=Inpaint(xyz,gap,19.75)
        r=np.zeros(cost.nr)
        jac=np.zeros((cost.nr,len(x)))
        self.assertTrue(cost.Evaluate([x],r,[jac]))
        for j in range(len(x)):
            h=np.zeros_like(x)
            h[j]=1e-4
            a,b=np.zeros_like(r),np.zeros_like(r)
            cost.Evaluate([x+h],a,None)
            cost.Evaluate([x-h],b,None)
            np.testing.assert_allclose(jac[:,j],(a-b)/(2*h[j]),atol=1e-8)


if __name__=='__main__':
    unittest.main()
