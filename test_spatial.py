import unittest
import tempfile
from pathlib import Path
import numpy as np
from spatial.sensors import Simulator, ROOT, patch
from spatial.belief import SHIFTS, Belief, alignment
from spatial.__main__ import collect


class SpatialTests(unittest.TestCase):
    def test_registration(self):
        grid = np.arange(81,dtype='uint8').reshape(9,9,1,1,1)
        for dy,dx in SHIFTS:
            p = alignment(patch(grid,(4,4)),patch(grid,(4+dy,4+dx)))
            self.assertEqual(SHIFTS[p.argmax()],(dy,dx))

    def test_anonymous_spawn(self):
        s = Simulator('firered','train',0)
        rng = np.random.default_rng(7)
        maps = []
        positions = set()
        for _ in range(12):
            maps.append(s.reset(rng))
            positions.add(tuple(s.pos))
            np.testing.assert_array_equal(s.observe(),patch(maps[-1],s.pos))
        self.assertGreater(len(positions),1)
        for board in maps:
            np.testing.assert_array_equal(board,maps[0])

    def test_disambiguation(self):
        grid = np.zeros((11,11,1,1,3),dtype='uint8')
        grid[3,6] = 220
        first = patch(grid,(3,3))
        loc = Belief(grid,first)
        self.assertEqual(loc.belief[3,3],loc.belief[7,3])
        prior = np.ones(9)/9
        forecast = loc.predict(prior)
        self.assertAlmostEqual(forecast.sum(),1)
        posterior = loc.update(first,patch(grid,(3,4)),prior)
        self.assertAlmostEqual(posterior.sum(),1)
        self.assertAlmostEqual(loc.belief.sum(),1)
        self.assertGreater(loc.belief[3,4],loc.belief[7,4])

    def test_train_fields_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d)/f'{i}.npz' for i in range(2)]
            for f in files:
                collect(Simulator('firered','train',0),32,8,42,f)
            with np.load(files[0]) as a, np.load(files[1]) as b:
                self.assertEqual(set(a.files),set('initial seed before action after posterior reset'.split()))
                self.assertEqual(a['before'].shape,(32,5,5,16,16,3))
                for field in a.files:
                    np.testing.assert_array_equal(a[field],b[field])

    @unittest.skipUnless((ROOT.parent/'poke'/'agent.html').exists(),'Requires local poke project')
    def test_paired_spawns(self):
        env = Simulator('poke','test',1)
        p,q = env.ambiguous_pairs()[0]
        self.assertFalse(np.array_equal(p,q))
        env.reset(None,p)
        local = env.observe()
        self.assertEqual(local.shape,(5,5,16,16,3))
        env.reset(None,q)
        np.testing.assert_array_equal(local,env.observe())
        for a in range(4):
            env.step(a)
            self.assertTrue(env.allowed[tuple(env.pos)])

