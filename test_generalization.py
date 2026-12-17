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

    def test_origin_attention_uses_center_and_same_action(self):
        import torch
        from spatial.generalization import movement_knn, origin_queries

        def focus(index):
            def forward(x,a):
                w=torch.zeros(len(x),25)
                w[:,index]=1
                return None,w
            return forward

        m=dict(view=np.zeros((2,25),int),shapes=[(1,2)])
        ref=torch.zeros(8,25,dtype=torch.long)
        ref[:4,12]=1
        result,means,masked=movement_knn(
            focus(13),focus(12),origin_queries(m),m,
            [(0,1),(0,-1),(1,0),(-1,0)],np.zeros((2,48),'f'),
            torch.eye(2).neg()+1,ref,np.repeat([0,1],4),
            torch.tensor([1.]*4+[0.]*4))
        uniform,restricted,scene=result
        self.assertAlmostEqual(scene[1],.5)
        self.assertAlmostEqual(scene[0],1/6)
        self.assertAlmostEqual(restricted[1],5/6)
        self.assertAlmostEqual(uniform[1],5/6)
        self.assertEqual(means[0][12],1)
        self.assertEqual(masked[0][13],1)
