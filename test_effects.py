import unittest
import numpy as np
from spatial.effects import effects, group


class TestEffects(unittest.TestCase):
    def test_registration(self):
        raw = np.arange(49).reshape(7,7)
        moves = [(0,1),(1,0),(0,-1),(-1,0)]
        before = np.repeat(raw[None,1:6,1:6],4,axis=0)
        after = np.stack([raw[1+y:6+y,1+x:6+x] for y,x in moves])
        ids,shift,valid = effects(before,after,moves,np.arange(4))
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(ids,[25,31,23,17])
        self.assertTrue((shift==7).all())
        self.assertTrue((effects(before,before,moves,np.arange(4))[1]==4).all())
        self.assertFalse(effects(before*0,before*0,moves,np.arange(4))[2].any())

    def test_frequency(self):
        g = group(np.array([[1,0],[100,0],[0,1]]))
        self.assertEqual(g[0],g[1])
        self.assertNotEqual(g[1],g[2])
