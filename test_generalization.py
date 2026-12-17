import unittest
import numpy as np
from spatial.generalization import overlay, invariant, score


class GeneralizationTests(unittest.TestCase):
    def test_strict_threshold(self):
        for dtype in ('f','d'):
            p=np.array([0,.199,.2,.5,.8,.801,1],dtype=dtype)
            np.testing.assert_array_equal(overlay(p),[2,2,0,0,0,1,1])

    def test_histogram_borrowing_and_density_cap(self):
        groups=np.array([[0,0,0],[1,0,0],[2,1,0],[3,2,1]])
        p=invariant(np.zeros(10,int),np.ones(10),groups)
        np.testing.assert_allclose(p,[11/12,12/14,.7,.5])

    def test_no_abstention_in_accuracy(self):
        p=np.array([1,2,0,0])
        truth=np.array([False,False,True,False])
        unknown=np.array([False,True,True,True])
        self.assertEqual(score(p,truth,unknown),[2,.5,1,1.,1])
        self.assertEqual(score(p*0,truth,unknown),[0,None,0,None,0])
