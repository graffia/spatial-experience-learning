"""Simulator boundary. Only initial() and observe() supply data to the learner."""
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# Simulator-private mapping. The learner gets only anonymous integer IDs.
_DELTAS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])


def patch(board, pos):
    r, c = pos
    return np.pad(board, ((2, 2), (2, 2), (0, 0), (0, 0), (0, 0)))[r:r+5, c:c+5].copy()


def pixels(tiles):
    h, w, s, _, _ = tiles.shape
    return tiles.transpose(0, 2, 1, 3, 4).reshape(h*s, w*s, 3)


def read_region(folder, source, index):
    folder = Path(folder)
    z = json.loads((folder/'zones.json').read_text())[index]
    x, y, w, h = (z[k] for k in ('x','y','w','h'))
    if index==3:  # exclude Pallet Town below Route 1
        h = 36
    box = (x, y, x+16*w, y+16*h)
    if not source or not Path(source).is_file():
        html = (folder/'agent.html').read_text(encoding='utf8')
        png = max(re.findall(r'iVBORw0KGgo[A-Za-z0-9+/=]+',html),key=len)
        source = io.BytesIO(base64.b64decode(png))
    with Image.open(source) as im, Image.open(folder/'mask.png') as mask:
        if im.size != mask.size or box[2]>im.width or box[3]>im.height:
            raise ValueError('Map and collision grid do not align')
        tiles = np.array(im.crop(box).convert('RGB')).reshape(h,16,w,16,3)
        allowed = np.array(mask.crop(box).convert('RGB'))[8::16,8::16,0]>127
    return tiles.transpose(0,2,1,3,4).copy(), allowed


class Simulator:
    def __init__(self, domain, split, index, seed=42, folder=ROOT.parent/'poke', source=None):
        self.domain = domain
        self._keys = np.random.default_rng(seed).permutation(4)
        if domain=='poke':
            self.board, self.allowed = read_region(folder,source,index)
        elif domain=='firered':
            from .firered import region
            self.board,self.allowed = region(index)
        else:
            raise ValueError(domain)
        self._start = self.board.copy()
        self.spawns = np.argwhere(self.allowed)

    def ambiguous_pairs(self):
        """Evaluation-only selection of starts yielding byte-identical observations."""
        groups = {}
        for pos in self.spawns:
            groups.setdefault(patch(self._start,pos).tobytes(),[]).append(pos)
        return [positions[:2] for positions in groups.values() if len(positions)>1]

    def reset(self, rng, start=None):
        self.pos = (self.spawns[rng.integers(len(self.spawns))] if start is None else start).copy()
        self.board = self._start.copy()
        return self._start.copy()

    def observe(self):
        return patch(self.board, self.pos)

    def step(self, action):
        move = self._keys[action]
        dest = self.pos + _DELTAS[move]
        if (dest>=0).all() and (dest<self.allowed.shape).all() and self.allowed[tuple(dest)]:
            self.pos = dest
        return False
