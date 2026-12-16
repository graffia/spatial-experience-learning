"""Paired continuous exploration using visual localization and online tile memory."""
from collections import deque
import csv
import json
import numpy as np
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from .belief import SHIFTS
from .sensors import Simulator, ROOT, _DELTAS

OUT = ROOT/'out'/'versions'
CHECKS = sorted(set([0,1,5,10,20,30,50,75]+list(range(100,10001,100))))


def windows(grid):
    return np.lib.stride_tricks.sliding_window_view(np.pad(grid,2,constant_values=-1),(5,5))


class Agent:
    def __init__(self, board, moves):
        self.moves = moves
        self.h,self.w = board.shape[:2]
        raw = board.reshape(self.h*self.w,-1)
        textures,self.ids = np.unique(raw,axis=0,return_inverse=True)
        self.ids = self.ids.ravel()
        self.codes = {t.tobytes():i for i,t in enumerate(textures)}
        self.codes.setdefault(bytes(raw.shape[1]),-1)
        grid = self.ids.reshape(self.h,self.w)
        # Exact observation index. Keep all ambiguous locations until a later view.
        obs = windows(grid).reshape(-1,25).copy()
        obs[obs==-1] = self.codes[bytes(raw.shape[1])]
        self.lookup = {}
        for i,v in enumerate(obs):
            self.lookup.setdefault(tuple(v),set()).add(i)
        self.possible = set()
        self.near = np.full((len(raw),4),-1,int)
        for i in range(len(raw)):
            r,c = divmod(i,self.w)
            for a,(dy,dx) in enumerate(moves):
                if 0<=r+dy<self.h and 0<=c+dx<self.w:
                    self.near[i,a] = (r+dy)*self.w+c+dx
        # Target appearance plus the layout of visual contrasts in its 5x5 context.
        rgb = textures.reshape(-1,4,4,4,4,3).mean((2,4)).reshape(len(textures),48)
        padded = np.vstack([rgb,np.zeros(48)])
        contrast = np.abs(padded[obs]-rgb[self.ids,None,:]).mean(2)
        self.dist = (.55*cdist(rgb[self.ids],rgb[self.ids],'cityblock')/48+
                     .45*cdist(contrast,contrast,'cityblock')/25).astype('f')
        self.memory = {}
        self.route = deque()
        self.prob = np.full(len(raw),.5)
        self.changed = False
        self.exhausted = False
        self.stale = 0

    def locate(self,view,action=None):
        key = tuple(self.codes[t.tobytes()] for t in view.reshape(25,-1))
        candidates = self.lookup[key]
        if action is not None:
            reachable = set()
            for p in self.possible:
                v=self.near[p,action]
                if v>=0 and self.memory.get(v,True):
                    reachable.add(v)
                if not self.memory.get(v,False):
                    reachable.add(p)
            candidates = candidates & reachable or candidates
        self.possible = candidates
        return min(candidates)

    def update(self,p,a,q):
        target = self.near[p,a]
        if target<0 or (p!=q and target!=q):
            self.route.clear()
            return
        if self.memory.get(target)!=(p!=q):
            self.memory[target] = p!=q
            self.changed = True
            self.exhausted = False
            self.stale = 0
        if p==q:
            self.route.clear()

    def predict(self):
        if self.changed:
            known = np.array(list(self.memory))
            y = np.array(list(self.memory.values()),float)
            dist = self.dist[:,known]
            k = min(7,len(y))
            ids = np.argpartition(dist,k-1,axis=1)[:,:k]
            weights = 1/(1+np.take_along_axis(dist,ids,1))
            same = self.ids[:,None]==self.ids[known[ids]]
            weights *= 1+4*same
            self.prob = (.01+(weights*y[ids]).sum(1))/(.02+weights.sum(1))
            self.changed = False
        return self.prob

    def priority(self,v,pr):
        return -abs(pr-.5)

    def choose(self,p,rng):
        self.stale += 1
        if self.stale>60:
            self.route.clear()
            if self.stale>=100:
                self.stale=0
            return int(rng.integers(4))
        if self.exhausted or len(self.possible)>1:
            self.route.clear()
            return int(rng.integers(4))
        if self.route:
            return self.route.popleft()
        # BFS over observed passable cells. Prioritize uncertain nearby targets.
        todo = deque([(p,())])
        visited = {p}
        frontier = []
        depth = None
        while todo:
            u,path = todo.popleft()
            if depth is not None and len(path)>depth:
                break
            for a,v in enumerate(self.near[u]):
                if v<0 or v in visited:
                    continue
                visited.add(v)
                if v not in self.memory:
                    depth = len(path)
                    frontier.append((v,path+(a,)))
                elif self.memory[v]:
                    todo.append((v,path+(a,)))
        if frontier:
            def uncertainty(item):
                v = item[0]
                if not self.memory:
                    return 0
                known = np.array(list(self.memory))
                d = self.dist[v,known]
                j = np.argsort(d,kind='stable')[:7]
                weights = (1+4*(self.ids[v]==self.ids[known[j]]))/(1+d[j])
                pr = (.01+sum(weights[i]*self.memory[known[t]] for i,t in enumerate(j)))/(.02+sum(weights))
                return self.priority(v,pr)+rng.random()*1e-6
            self.route.extend(max(frontier,key=uncertainty)[1])
            return self.route.popleft()
        self.exhausted = True
        return int(rng.integers(4))


def trial(env,start,moves,active,seed,agent_type=Agent):
    rng = np.random.default_rng(seed)
    board = env.reset(rng,start)
    agent = agent_type(board,moves)
    p = agent.locate(env.observe())
    seen = np.zeros(env.allowed.size,bool)
    history,snapshots = [],{}
    exhausted = None
    for t in range(10001):
        if t in CHECKS:
            snapshots[t]=(seen.copy(),agent.predict().copy())
        if t==10000:
            break
        if active:
            a = agent.choose(p,rng)
            if agent.exhausted and exhausted is None:
                exhausted = t
        else:
            a = int(rng.integers(4))
        # Evaluation only. No ground truth enters action selection or memory.
        old = env.pos.copy()
        target = old+_DELTAS[env._keys[a]]
        cell = -1
        if (target>=0).all() and (target<env.allowed.shape).all():
            cell = int(target@np.array([env.allowed.shape[1],1]))
            seen[cell]=True
        env.step(a)
        certain = len(agent.possible)==1
        q = agent.locate(env.observe(),a)
        if certain and len(agent.possible)==1:
            agent.update(p,a,q)
            if not agent.exhausted:
                exhausted=None
        else:
            agent.route.clear()
        history.append([int(a),cell,int(np.ravel_multi_index(env.pos,env.allowed.shape)),int(q)])
        p = q
    return snapshots,history,exhausted


def run(feedback=None):
    folder=OUT/('feedback' if feedback else 'long')
    modes=('active','feedback') if feedback else ('random','active')
    folder.mkdir(exist_ok=True)
    summary={}
    for d in ('poke','firered'):
        with np.load(OUT/d/'experience.npz') as src:
            moves=[]
            for a in range(4):
                mass=src['posterior'][src['action']==a].sum(0)
                mass[4]=0
                moves.append(SHIFTS[mass.argmax()])
        for region in (2,1,3):
            env=Simulator(d,'test',region)
            # Experiment design only: one seeded spawn in the largest connected component.
            components,_=label(env.allowed)
            largest=np.bincount(components.ravel())[1:].argmax()+1
            starts=np.argwhere(components==largest)
            seed=42+region
            start=starts[np.random.default_rng(seed).integers(len(starts))]
            truth=env.allowed.ravel()
            key=f'{d}_{region}'
            if feedback:
                with np.load(OUT/'long'/f'{key}.npz') as src:
                    hist=src['active']
                    first=np.full(len(truth),10001)
                    for step,cell in enumerate(hist[:,1],1):
                        if cell>=0:
                            first[cell]=min(step,first[cell])
                    baseline={t:(first<=t,src_prob) for t,src_prob in zip(CHECKS,src['prob'][1])}
                pair=[(baseline,hist,None),trial(env,start,moves,True,seed,feedback)]
            else:
                pair=[trial(env,start,moves,a,seed) for a in (False,True)]
            records=[]
            for t in CHECKS:
                common=~(pair[0][0][t][0]|pair[1][0][t][0])
                for mode,(snaps,hist,end) in zip(modes,pair):
                    seen,prob=snaps[t]
                    correct=(prob>.5)==truth
                    def accuracy(mask):
                        return float(correct[mask].mean()) if mask.any() and t else None
                    records.append(dict(step=t,mode=mode,covered=int(seen.sum()),coverage=float(seen.mean()),
                                        unseen=int((~seen).sum()),accuracy=accuracy(~seen),
                                        common=int(common.sum()),matched=accuracy(common),
                                        confident=float((np.abs(prob[~seen]-.5)>=.2).mean()) if (~seen).any() else None))
            summary[key]=dict(start=start.tolist(),total=len(truth),exhausted=pair[1][2],records=records)
            np.savez_compressed(folder/f'{key}.npz',**dict(zip(modes,[v[1] for v in pair])),
                                steps=CHECKS,prob=np.array([[s[t][1] for t in CHECKS] for s,_,_ in pair]))
            print(key,records[-2:],pair[1][2],flush=True)
    (folder/'summary.json').write_text(json.dumps(summary))
    with (folder/'curves.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['map',*records[0]])
        writer.writeheader()
        for k,m in summary.items():
            writer.writerows(dict(map=k,**r) for r in m['records'])


if __name__=='__main__':
    run()
