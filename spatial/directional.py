"""Recollect, train and evaluate on directional terrain without altering legacy runs."""
import csv
import hashlib
import json
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from threadpoolctl import threadpool_limits
from .attention import SceneAttention, train, OUT, DOMAINS
from .belief import Belief, SHIFTS
from .entry_clusters import clusters, incoming, DEST, NAMES
from .entry_probes import probe
from .learner import features
from .terrain import TerrainSimulator
from .sensors import _DELTAS

OFFSETS = SHIFTS + [(-2,0),(2,0),(0,-2),(0,2)]


class HopNet(SceneAttention):
    def __init__(self):
        super().__init__()
        self.out[-1] = torch.nn.Linear(64,len(OFFSETS))


def fit(domain):
    env = TerrainSimulator(domain,'train',0)
    rng = np.random.default_rng(142)
    prior = np.full(len(OFFSETS),1/len(OFFSETS))
    records = []
    for i in range(2000):
        if i%30==0:
            board = env.reset(rng)
            before = env.observe()
            loc = Belief(board,before,OFFSETS)
        a = int(rng.integers(4))
        loc.predict(prior)
        origin = env.pos.copy()
        env.step(a)
        after = env.observe()
        records.append((before,a,after,loc.update(before,after,prior),int(abs(env.pos-origin).sum())))
        before = after
    x,a,after,y,steps = map(np.stack,zip(*records))
    folder = OUT/'directional'/domain
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'experience.npz'
    np.savez_compressed(path,before=x,action=a,after=after,posterior=y,eval_steps=steps)
    moves = []
    for k in range(4):
        mass = y[:50][a[:50]==k].sum(0)
        moves.append(max(SHIFTS,key=lambda m:mass[OFFSETS.index(m)] if sum(map(abs,m))==1 else -1))
    assert len(set(moves))==4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    inputs = tuple(torch.as_tensor(v,device=device) for v in (features(x),a,y.astype('f')))
    net,curve = train(folder,HopNet,42,inputs,device,hashlib.sha256(path.read_bytes()).hexdigest(),False)
    return net.cpu(),moves,dict(counts=np.bincount(steps,minlength=3).tolist(),loss=curve)


def signature(obs):
    # Keep direction-specific jumps even if flanking cells are unavailable.
    known = obs[obs>=0]
    if not len(known):
        return -1
    if np.all(known==0):
        return 0
    if np.all(known==1):
        return 15
    if np.any(known==2) and not np.any(known==1):
        return 16+sum(1<<i for i,b in enumerate(obs) if b==2)
    return 32+int(''.join(str(int(b)+1) for b in obs),4)


def metrics(rows,col):
    a=np.array([r for r in rows if r[col]>=0])
    return [[float(fn(a[:,i],a[:,j])) for fn in (adjusted_mutual_info_score,adjusted_rand_score)]
            for i,j in ((3,4),(3,col),(4,col))]


def evaluate(domain):
    net,moves,training=fit(domain)
    chunks=[]
    for r in (1,2,3):
        env=TerrainSimulator(domain,'test',r)
        xy,rgb,p,jump=incoming(net,moves,env.board,OFFSETS)
        obs=probe(env)[tuple(xy.T)]
        chunks.append((np.column_stack((np.full(len(p),r),xy)),rgb,p,jump,obs))
    coords,rgb,p,jump,obs=[np.concatenate(c) for c in zip(*chunks)]
    visual=clusters(PCA(32,svd_solver='randomized',random_state=42).fit_transform(
        rgb.reshape(len(p),-1).astype(float)))
    entry=clusters(p)
    rows=[]
    for (r,y,x),v,e,pr,j,b in zip(coords,visual,entry,p,jump,obs):
        group=signature(b)
        rows.append([int(r),int(y),int(x),int(v),int(e),group if min(b)>=0 else -1,
                     *pr.tolist(),*b.tolist(),group,*j.tolist()])
    with (DEST/f'{domain}_directional.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['map','row','col','visual','prediction','complete',*'ABCD',
                    *['observed_'+a for a in 'ABCD'],'profile',*['jump_'+a for a in 'ABCD']])
        w.writerows([[NAMES[r],*v] for r,*v in rows])
    known=obs>=0
    guessed=np.stack([1-p,p-jump,jump],axis=-1).argmax(2)
    stats=dict(trials=int(known.sum()),jumps=int((obs==2).sum()),
               hits=int(((guessed==2)&(obs==2)).sum()),predicted=int(((guessed==2)&known).sum()),
               wrong=int(((guessed!=obs)&known).sum()),train=training)
    print(domain,training['counts'],stats['jumps'],stats['hits'],stats['predicted'],metrics(rows,14))
    return dict(rows=rows,actions=_DELTAS[env._keys].tolist(),summary=stats,
                scores=metrics(rows,5),extended=metrics(rows,14))


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        data={d:evaluate(d) for d in DOMAINS}
    (DEST/'directional.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    run()
