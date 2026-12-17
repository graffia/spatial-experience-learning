import json
import unittest
import numpy as np
from spatial.navigation import scenario, shortest
from spatial.sensors import ROOT,_DELTAS


class NavigationReplay(unittest.TestCase):
    def test_replay(self):
        routes=json.loads((ROOT/'results'/'navigation.json').read_text())
        self.assertEqual(len(routes),8)
        for key,route in routes.items():
            d,r=key.split('_')
            env,start,goal=scenario(d,int(r))
            self.assertEqual(list(start),route['start'])
            self.assertEqual(list(goal),route['goal'])
            self.assertEqual(shortest(env.allowed,start,goal),route['shortest'])
            self.assertEqual(len(route['runs']),5)
            for run in route['runs'].values():
                env.reset(None,np.array(start))
                collisions=0
                errors=[]
                for t,step in enumerate(run['trace']):
                    if t:
                        prev=env.pos.copy()
                        action=step['action']
                        expected=prev+_DELTAS[env._keys[action]]
                        self.assertEqual(expected.tolist(),step['target'])
                        env.step(action)
                        hit=np.array_equal(prev,env.pos)
                        self.assertEqual(hit,step['collision'])
                        collisions+=hit
                    self.assertEqual(step['actual'],env.pos.tolist())
                    errors.append(np.abs(env.pos-step['estimate']).sum())
                self.assertEqual(t,run['steps'])
                self.assertEqual(run['collisions'],collisions)
                self.assertEqual(run['reached'],tuple(env.pos)==goal)
                self.assertAlmostEqual(run['accuracy'],errors.count(0)/len(errors))
                self.assertAlmostEqual(run['mae'],np.mean(errors))
                if run['reached']:
                    self.assertGreaterEqual(t-collisions,route['shortest'])


    def test_metric_boundaries(self):
        from spatial.navigation import score_navigation
        def row(target,p,collision):
            return dict(estimate=[1,2],actual=[0,0],target=[0,target],predicted=p,collision=collision)
        frames=[row(0,None,False),row(1,.3,True),row(1,.5,True),row(2,.7,False),row(3,.8,True)]
        scores=score_navigation(frames)
        self.assertEqual(scores,dict(action_error_rate=.5,unexpected_collisions=1,probes=2))
        self.assertIsNone(frames[0]['action_error'])
        self.assertEqual(frames[0]['location_error'],3)
