"""Local on-foot terrain transitions for the four benchmark maps."""
from functools import lru_cache
import numpy as np
import requests
from .firered import fetch, REGIONS
from .sensors import Simulator, ROOT, _DELTAS

RED_REV = '1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7'
# pret/pokered data/tilesets/{collision_tile_ids,ledge_tiles}.asm
LAND = [0,16,27,32,33,35,44,45,46,48,49,51,57,60,62,82,84,88,91]
PAIRS = {1:{(44,55),(57,54),(57,55)},2:{(44,39),(57,39)},
         3:{(44,13),(44,29),(57,13)}}
# Direction indices follow _DELTAS north,south,west,east.
JUMP = (0x3a,0x3b,0x39,0x38)
BARRIERS = ({50,52,53},{51,54,55},{49,53,55},{48,52,54})


def red_file(name):
    path = ROOT/'out'/'red-input'/RED_REV/name
    if not path.exists():
        response = requests.get(f'https://raw.githubusercontent.com/pret/pokered/{RED_REV}/{name}',timeout=30)
        response.raise_for_status()
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(response.content)
    return np.fromfile(path,'u1')


@lru_cache(None)
def terrain(domain, index, h, w):
    name,_,_,secondary = REGIONS[index]
    if domain=='poke':
        blocks = red_file(f'maps/{name}.blk').reshape(h//2,w//2)
        bank = red_file('gfx/blocksets/overworld.bst').reshape(-1,4,4)
        # Each 32px block contains four steps. Collision uses lower-left 8px tile.
        cells = bank[blocks].transpose(0,2,1,3).reshape(2*h,2*w)[1::2,::2]
        return cells, np.isin(cells,LAND)
    grid = np.frombuffer(fetch(f'layouts/{name}/map.bin'),'<u2').reshape(h,w)
    attrs = [np.frombuffer(fetch(f'tilesets/{s}/metatile_attributes.bin'),'<u4')
             for s in ('primary/general','secondary/'+secondary)]
    assert len(attrs[0])==640
    return np.concatenate(attrs)[grid&1023]&0x1ff, (grid&0xc00)==0


class TerrainSimulator(Simulator):
    def __init__(self,domain,split,index,seed=42):
        super().__init__(domain,split,index,seed)
        self.cells,self.allowed=terrain(domain,index,*self.allowed.shape)
        self.spawns=np.argwhere(self.allowed)

    def step(self,action):
        k=int(self._keys[action])
        delta=_DELTAS[k]
        target=self.pos+delta
        if np.any(target<0) or np.any(target>=self.allowed.shape):
            return False
        src,dst=int(self.cells[tuple(self.pos)]),int(self.cells[tuple(target)])
        if self.domain=='poke':
            jump=(src,dst) in PAIRS.get(k,())
        else:
            jump=dst==JUMP[k]
            if src in BARRIERS[k] or dst in BARRIERS[k^1]:
                return False
        if jump:
            target=target+delta
            if np.any(target<0) or np.any(target>=self.allowed.shape):
                return False
        if self.allowed[tuple(target)]:
            self.pos=target
        return False
