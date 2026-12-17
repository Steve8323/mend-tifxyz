import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image
from test_mend import plane
from repair import FILES,inspect,export,read_mesh
from curvature import third_order
from mend import bend

class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.t=TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        d=Path(self.t.name)
        self.src=d/'src.tifxyz'
        self.dst=d/'dst.tifxyz'
        self.review=d/'review.json'
        self.src.mkdir()
        x,g=plane()
        self.original=x.copy()
        self.gap=g.copy()
        g[14:16,17:20]=True
        x[g]=-1
        self.x=x
        for j,k in enumerate("xyz"):
            Image.fromarray(x[...,j]).save(self.src/(k+'.tif'))
        self.meta=self.src/'meta.json'
        self.meta.write_text(json.dumps(dict(format='tifxyz',scale=[.05,.05],type='seg')))
        self.card=inspect(self.src)[0]
        self.review.write_text(json.dumps(self.card))

    def test_independent_of_hidden_values(self):
        x=self.x[4:14,5:15].astype(float)
        g=self.gap[4:14,5:15]
        v=third_order(x,g)
        np.testing.assert_allclose(v,self.original[self.gap],atol=.001)
        x[g]=5e8
        np.testing.assert_array_equal(third_order(x,g),v)
        np.testing.assert_allclose(third_order(x,g,0),bend(x,g),atol=.00001)

    def test_adaptive_default(self):
        self.assertEqual(self.card["method"], "adaptive")
        self.assertEqual(self.card,inspect(self.src,"adaptive")[0])
        self.assertEqual(inspect(self.src,"third")[0]["method"],"third")
        with self.assertRaises(ValueError):
            inspect(self.src,"unknown")

    def test_explicit_third_order(self):
        self.review.write_text(json.dumps(inspect(self.src,"third")[0]))
        receipt=export(self.src,self.dst,self.review,[1])
        self.assertEqual(receipt["method"], "third")
        self.assertTrue(receipt["all_unchanged"])

    def test_selected_only(self):
        r=export(self.src,self.dst,self.review,[1])
        self.assertTrue(r['all_unchanged'])
        y,ok,m=read_mesh(self.dst)
        self.assertTrue(ok[self.gap].all())
        np.testing.assert_array_equal(self.x[~self.gap].view('u4'),y[~self.gap].view('u4'))
        self.assertEqual(sorted(q.name for q in self.dst.iterdir()),FILES)
        self.assertEqual(m['scale'],[.05,.05])
        self.assertFalse(ok[14:16,17:20].any())
        with self.assertRaises(ValueError):
            export(self.src,self.dst,self.review,[2])

    def test_stale_source_rejected(self):
        self.meta.write_text(self.meta.read_text()+' ')
        with self.assertRaises(ValueError):
            export(self.src,self.dst,self.review,[1])
        self.assertFalse(self.dst.exists())

    def test_invalid_selection(self):
        for ids in ([],[1,1],[6]):
            with self.assertRaises(ValueError):
                export(self.src,self.dst,self.review,ids)
        with self.assertRaises(ValueError):
            export(self.src,self.src/'bad.tifxyz',self.review,[1])

    def test_auxiliary_mask(self):
        (self.src/'mask.tif').touch()
        with self.assertRaises(ValueError):
            inspect(self.src)
if __name__=='__main__':
    unittest.main()
