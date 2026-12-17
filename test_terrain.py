import json
import unittest
import numpy as np
from spatial.directional import DEST, OFFSETS, signature
from spatial.terrain import TerrainSimulator, JUMP
from spatial.sensors import _DELTAS
from spatial.belief import alignment


class TerrainTests(unittest.TestCase):
    def test_every_direction_and_reverse(self):
        for game, cases in [('poke', [(1,55),(2,39),(3,13)]),
                            ('firered', list(enumerate(JUMP)))]:
            for k,ledge in cases:
                env=TerrainSimulator.__new__(TerrainSimulator)
                env.domain=game
                env._keys=np.arange(4)
                env.allowed=np.ones((5,5),bool)
                env.allowed[2,2]=False
                env.cells=np.full((5,5),44)
                env.cells[2,2]=ledge
                env.pos=np.array([2,2])-_DELTAS[k]
                end=env.pos+2*_DELTAS[k]
                env.step(k)
                np.testing.assert_array_equal(env.pos,end)
                env.step(k^1)
                np.testing.assert_array_equal(env.pos,end)

    def test_red_requires_matching_origin_and_fr_checks_edges(self):
        env=TerrainSimulator.__new__(TerrainSimulator)
        env._keys=np.arange(4)
        env.pos=np.array([1,1])
        env.allowed=np.ones((4,4),bool)
        env.cells=np.zeros((4,4),int)
        env.domain='poke'
        env.cells[2,1]=55
        env.allowed[2,1]=False
        env.step(1)
        np.testing.assert_array_equal(env.pos,[1,1])
        env.domain='firered'
        env.allowed[:]=True
        for start,end in [(51,0),(0,50)]:
            env.cells[1,1],env.cells[2,1]=start,end
            env.step(1)
            np.testing.assert_array_equal(env.pos,[1,1])

    def test_two_cell_registration(self):
        board=np.arange(35).reshape(7,5,1,1,1)
        self.assertEqual(OFFSETS[alignment(board[:5],board[2:],OFFSETS).argmax()],(2,0))

    def test_records(self):
        results=json.loads((DEST/'directional.json').read_bytes())
        for domain,n in [('poke',123),('firered',144)]:
            data=results[domain]
            hops=0
            for r in data['rows']:
                obs=np.array(r[10:14])
                self.assertEqual(signature(obs),r[14])
                self.assertEqual(r[5],r[14] if min(obs)>=0 else -1)
                if 2 in obs:
                    self.assertEqual(list(obs[2:]),[2,0])
                    hops+=1
            self.assertEqual(hops,n)
            self.assertEqual(data['summary']['jumps'],n)
