"""Bayesian grid filter. No simulator imports or ground-truth observations."""
from itertools import product
import numpy as np

# Generic 3x3 image registration search, including diagonal displacements.
SHIFTS = list(product(range(-1,2),repeat=2))


def offset_views(array, dy, dx):
    h,w = array.shape[:2]
    return array[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)]


def alignment(before, after, shifts=SHIFTS):
    # Compare the same world region in the two moving viewports.
    matches = (before==after).all(axis=(2,3,4))
    if matches.all():
        return np.array([1. if shift==(0,0) else 0. for shift in shifts])
    costs = []
    for dy,dx in shifts:
        a = offset_views(before,dy,dx)
        b = offset_views(after,-dy,-dx)
        costs.append(np.any(a!=b,axis=(2,3,4)).mean())
    scores = np.exp(-45*(np.array(costs)-min(costs)))
    return scores/scores.sum()


def shift(grid, dy, dx):
    out = np.zeros_like(grid)
    offset_views(out,dy,dx)[:] = offset_views(grid,-dy,-dx)
    return out


def normalize(x):
    return x / max(x.sum(),1e-300)


class Belief:
    def __init__(self, initial, observation, shifts=SHIFTS):
        self.shifts = shifts
        # Lossless RGB dictionary, local to this episode. No semantic IDs.
        self.codes = {}
        self.map = self.encode(initial)
        self.original = self.map.copy()
        self.rgb = initial.copy()
        self.belief = normalize(self.likelihood(observation))
        self.single = self.belief.copy()

    def encode(self, tiles):
        ids = [self.codes.setdefault(t.tobytes(),len(self.codes)+1)
               for t in tiles.reshape(-1,*tiles.shape[2:])]
        return np.array(ids).reshape(tiles.shape[:2])

    def likelihood(self, observation, static=False):
        border = self.encode(np.zeros_like(observation[:1,:1])).item()
        patches = np.lib.stride_tricks.sliding_window_view(
            np.pad(self.original if static else self.map,2,constant_values=border),(5,5))
        mismatch = (patches!=self.encode(observation)).sum(axis=(-2,-1))
        return np.exp(-1.5*(mismatch-mismatch.min()))

    def predict(self, prior):
        self.paths = np.stack([shift(self.belief,*s) for s in self.shifts])
        return normalize(np.einsum('i,ijk->jk',prior,self.paths))

    def update(self, before, after, prior):
        like = self.likelihood(after)
        self.single = normalize(self.likelihood(after,static=True))
        evidence = alignment(before,after,self.shifts)
        # Allow visual evidence to override mistaken action priors.
        joint = self.paths * like * ((.9*prior+.1/len(prior))*evidence)[:,None,None]
        joint += 1e-5 * like * evidence[:,None,None] / like.size
        self.belief = normalize(joint.sum(axis=0))
        posterior = normalize(joint.sum(axis=(1,2)))
        if self.belief.max() >= .90:
            r,c = np.unravel_index(self.belief.argmax(),self.belief.shape)
            h,w = self.map.shape
            top,left = max(0,r-2),max(0,c-2)
            bottom,right = min(h,r+3),min(w,c+3)
            visible = after[top-r+2:bottom-r+2,left-c+2:right-c+2]
            self.rgb[top:bottom,left:right] = visible
            self.map[top:bottom,left:right] = self.encode(visible)
        return posterior

    def expected_view(self, forecast, initial):
        r,c = np.unravel_index(forecast.argmax(),forecast.shape)
        return np.pad(initial,((2,2),(2,2),(0,0),(0,0),(0,0)))[r:r+5,c:c+5]

