import unittest
import numpy as np
from MURSA import predict, VIEW_ORDER, binary_decision

class MursaTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(9).normal(size=(32,4))
        self.names = ['a','b','c','d']
        self.mapping = [dict(metric=x,view=v,orientation=o) for x,v,o in zip(self.names,VIEW_ORDER,[1,-1,0,None])]
    def test_no_labels_and_decomposition(self):
        r=predict(self.X,self.names,self.mapping)
        self.assertTrue(np.isfinite(r['s']).all())
        self.assertTrue(((r['s']>=0)&(r['s']<=1)).all())
        np.testing.assert_allclose(r['phi_refined'].sum(axis=1),r['s'],atol=1e-7)
        np.testing.assert_allclose(np.asarray(r['P'].sum(axis=1)).ravel(),1,atol=1e-10)
        np.testing.assert_allclose(r['s'],predict(self.X,self.names,self.mapping)['s'],atol=1e-10)
    def test_beta_zero(self):
        r=predict(self.X,self.names,self.mapping,beta=0)
        np.testing.assert_allclose(r['s'],r['coupling']['b'])
    def test_constant_score_fallback(self):
        y,_=binary_decision(np.ones(12))
        self.assertEqual(y.sum(),0)
    def test_missing_mapping(self):
        with self.assertRaises(ValueError):
            predict(self.X,self.names,self.mapping[:-1])
