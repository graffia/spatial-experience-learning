"""Validate trajectories and export compact seed-level metrics."""
import csv
import json
import numpy as np
from scipy.stats import t
from .seeds import DEST,SEEDS,MAPS,CHECKS,Simulator,OUT
from .sensors import _DELTAS,ROOT


def score(env,path):
    h,w=env.allowed.shape
    truth=env.allowed.ravel()
    with np.load(path) as f:
        history,prob,start=f['history'],f['prob'],f['start']
    assert history.shape==(2,10000,4)
    assert np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
    first=np.full((2,len(truth)),10001)
    for i,hist in enumerate(history):
        a,cell,pos,_=hist.T
        prev=np.r_[start@np.array([w,1]),pos[:-1]]
        y,x=np.asarray(divmod(prev,w))+np.asarray(_DELTAS)[env._keys[a]].T
        target=np.where((x>=0)&(x<w)&(y>=0)&(y<h),y*w+x,-1)
        np.testing.assert_array_equal(cell,target)
        np.testing.assert_array_equal(pos,np.where((target>=0)&truth[target],target,prev))
        valid=cell>=0
        np.minimum.at(first[i],cell[valid],np.arange(1,10001)[valid])
    unseen=first[:,None,:]>np.array(CHECKS)[None,:,None]
    common=unseen.all(0)
    correct=(prob>.5)==truth
    def accuracy(mask):
        return (correct&mask).sum(2)/mask.sum(-1)
    return np.stack([1-unseen.mean(2),accuracy(common),accuracy(unseen)],axis=-1)[:,1:,:]


def build():
    maps={}
    for d,r in MAPS:
        env=Simulator(d,'test',r)
        key=f'{d}_{r}'
        values=np.array([score(env,DEST/f'{s}_{key}.npz') for s in SEEDS])
        with np.load(OUT/'feedback'/f'{key}.npz') as orig,np.load(DEST/f'42_{key}.npz') as repeat:
            np.testing.assert_array_equal(orig['active'],repeat['history'][0])
            np.testing.assert_array_equal(orig['feedback'],repeat['history'][1])
        maps[key]=values
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    crit=t.ppf(.975,len(SEEDS)-1)
    avg=np.mean(list(maps.values()),axis=0)
    with (dest/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['map','step','metric','active','feedback','delta','lower95','upper95','wins','ties','losses'])
        for key,values in dict(all=avg,**maps).items():
            for j,step in enumerate(CHECKS[1:]):
                for k,metric in enumerate(('coverage','matched','accuracy')):
                    a,b=values[:,:,j,k].T
                    diff=b-a
                    margin=crit*diff.std(ddof=1)/np.sqrt(len(diff))
                    row=[key,step,metric,a.mean(),b.mean(),diff.mean(),diff.mean()-margin,diff.mean()+margin,
                         sum(diff>0),sum(diff==0),sum(diff<0)]
                    writer.writerow(row)
                    if key=='all' and step in (100,1000,10000):
                        print(row)
    data=dict(seeds=SEEDS,steps=CHECKS[1:],critical=crit,maps={k:v.round(10).tolist() for k,v in maps.items()})
    (dest/'seeds.json').write_text(json.dumps(data,separators=(',',':')))


if __name__=='__main__':
    build()
