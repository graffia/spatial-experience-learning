"""Reconstruct the original acquisition runs. Never infer paths between resets."""
import json
import csv
import numpy as np
from .sensors import ROOT, Simulator, _DELTAS


def replay(domain):
    with np.load(ROOT/'out'/'versions'/domain/'experience.npz') as f:
        seed=int(f['seed'])
        env=Simulator(domain,'train',0,seed)
        np.testing.assert_array_equal(env.board,f['initial'])
        actions,resets,before,after=(f[k] for k in ('action','reset','before','after'))
    rng=np.random.default_rng(seed+100)
    h,w=env.allowed.shape
    first=np.full((3,h,w),len(actions)+1,int)
    frames=[]
    episode=0
    collisions=0
    def observe(t):
        y,x=env.pos
        area=first[0,max(y-2,0):y+3,max(x-2,0):x+3]
        np.minimum(area,t,out=area)
        first[2,y,x]=min(first[2,y,x],t)
    def record(t,a,reset):
        counts=(first<=t).sum((1,2)).tolist()
        frames.append([int(env.pos[0]*w+env.pos[1]),episode,a,reset,collisions,*counts])
    for i,a in enumerate(actions):
        if resets[i]:
            env.reset(rng)
            episode+=1
            observe(0 if i==0 else i+1)
            if i==0:
                record(0,None,None)
        np.testing.assert_array_equal(env.observe(),before[i])
        if rng.integers(4)!=a:
            raise ValueError('Action stream mismatch')
        old=env.pos.copy()
        y,x=old+_DELTAS[env._keys[a]]
        if 0<=y<h and 0<=x<w:
            first[1,y,x]=min(first[1,y,x],i+1)
        env.step(a)
        np.testing.assert_array_equal(env.observe(),after[i])
        collisions+=int(np.array_equal(old,env.pos))
        observe(i+1)
        record(i+1,int(a),int(old[0]*w+old[1]) if resets[i] else None)
    return dict(w=w,h=h,first=first.reshape(3,-1).tolist(),frames=frames)


if __name__=='__main__':
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    data={d:replay(d) for d in ('poke','firered')}
    (out/'training_coverage.json').write_text(json.dumps(data,separators=(',',':')))
    with (out/'training_coverage.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('domain step episode action collisions seen attempted visited total'.split())
        for d,m in data.items():
            print(d,m['w']*m['h'],m['frames'][-1])
            for t,(_,e,a,_,hits,*counts) in enumerate(m['frames']):
                writer.writerow([d,t,e,a,hits,*counts,m['w']*m['h']])
