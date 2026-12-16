import unittest
import numpy as np
from spatial.transfer import retrieve, local_windows, codes


class WorldTransfer(unittest.TestCase):
    def test_action_centered_window(self):
        obs=np.arange(25).reshape(1,5,5)
        view=local_windows(obs,np.array([0]),[(0,1)])
        np.testing.assert_array_equal(view[0],obs[0,1:4,2:5].ravel())

    def test_context_changes_neighbor(self):
        # Tile 0 is closer to reference 1, but its surroundings match 2.
        rgb=np.repeat(np.array([[10],[11],[15],[255]]),48,axis=1)
        ref=np.array([[3]*9,[0]*9])
        ref[:,4]=[1,2]
        q=np.array([[0]*9,[3]*9,[0]*9])
        q[:,4]=0
        q[2,0]=-1
        visual,context=retrieve(q,rgb,ref,np.array([4,7]))
        self.assertEqual(visual[0],'1')
        self.assertEqual(context,'210')

    def test_threshold_and_missing_support(self):
        d=np.array([10,20,35,36,1])
        self.assertEqual(codes(d,np.ones(5,bool),np.array([1,1,1,1,0],bool)),'24600')
