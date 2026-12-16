"""Paired trials. One independent replicate averages the same six maps."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import label
from .feedback import Feedback
from .longrun import Agent, OUT, CHECKS, SHIFTS, Simulator, trial

DEST=OUT/'seeds'
SEEDS=(42,137,271,509,881,1031,1237,1559,1867,2027)
MAPS=[(d,r) for r in (2,1,3) for d in ('poke','firered')]


def experiment(job):
    base,d,r=job
    path=DEST/f'{base}_{d}_{r}.npz'
    if path.exists():
        return
    with np.load(OUT/d/'experience.npz') as src:
        moves=[]
        for a in range(4):
            mass=src['posterior'][src['action']==a].sum(0)
            mass[4]=0
            moves.append(SHIFTS[mass.argmax()])
    env=Simulator(d,'test',r)
    components,_=label(env.allowed)
    starts=np.argwhere(components==np.bincount(components.ravel())[1:].argmax()+1)
    seed=base+r
    start=starts[np.random.default_rng(seed).integers(len(starts))]
    pair=[trial(env,start,moves,True,seed,cls) for cls in (Agent,Feedback)]
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,start=start,history=[p[1] for p in pair],
        prob=[[p[0][t][1] for t in CHECKS] for p in pair])
    tmp.replace(path)
    print(path.name,flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(experiment,[(s,d,r) for s in SEEDS for d,r in MAPS]))

