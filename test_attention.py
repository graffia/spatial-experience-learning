import unittest
import torch
from spatial.attention import SceneAttention, LocalNet, probe


class AttentionTests(unittest.TestCase):
    def test_equal_start_and_adaptive_keys(self):
        torch.manual_seed(42)
        fixed=LocalNet()
        torch.manual_seed(42)
        scene=SceneAttention()
        x=torch.rand(8,25,48)*255
        a=torch.arange(8)%4
        for left,right in zip(fixed(x,a),scene(x,a)):
            torch.testing.assert_close(left,right)
        with torch.no_grad():
            scene.key[-1].weight.fill_diagonal_(.2)
        logits,weights=scene(x,a)
        torch.testing.assert_close(weights.sum(1),torch.ones(8))
        self.assertFalse(torch.allclose(weights[0],weights[4]))
        self.assertEqual(logits.shape,(8,9))

    def test_occlusion_isolates_single_tile(self):
        class Single(torch.nn.Module):
            def forward(self,x,a):
                z=x[:,6,0]
                return torch.stack((z,1-z),1),x[:,:,0]
        x=torch.zeros(4,25,48)
        x[:,6,0]=torch.tensor([0.,1.,1.,0.])
        original=x.clone()
        a=torch.zeros(4,dtype=torch.long)
        y=torch.tensor([1,0,0,1])
        area=torch.tensor([1,1,2,2])
        _,_,drop,_,_,_,swap=probe(Single(),x,a,y,torch.zeros(48),area)
        self.assertEqual(drop[:,6].mean(),.5)
        self.assertEqual(swap[:,6].mean(),1.)
        self.assertEqual(swap.sum(),4.)
        self.assertTrue(torch.equal(x,original))
