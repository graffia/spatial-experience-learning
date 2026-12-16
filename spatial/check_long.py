"""Replay stored actions, check scoring independently and plot equal-map means."""
import json
import numpy as np
from matplotlib.figure import Figure
from .longrun import OUT,CHECKS
from .sensors import Simulator,_DELTAS


def check(feedback=False):
    modes=('active','feedback') if feedback else ('random','active')
    folder=OUT/('feedback' if feedback else 'long')
    data=json.loads((folder/'summary.json').read_text())
    assert len(data)==6
    for key,m in data.items():
        d,n=key.split('_')
        env=Simulator(d,'test',int(n))
        truth=env.allowed.ravel()
        with np.load(folder/f'{key}.npz') as f:
            np.testing.assert_array_equal(f['steps'],CHECKS)
            probs=f['prob']
            first=np.full((2,len(truth)),10001)
            for i,mode in enumerate(modes):
                env.reset(None,np.array(m['start']))
                history=f[mode]
                assert history.shape==(10000,4)
                for t,(a,cell,pos,_) in enumerate(history,1):
                    y,x=env.pos+_DELTAS[env._keys[a]]
                    h,w=env.allowed.shape
                    expected=y*w+x if 0<=y<h and 0<=x<w else -1
                    assert cell==expected
                    if cell>=0:
                        first[i,cell]=min(t,first[i,cell])
                    env.step(a)
                    assert pos==env.pos[0]*w+env.pos[1]
        for j,t in enumerate(CHECKS):
            both=(first>t).all(0)
            for i in range(2):
                r=m['records'][2*j+i]
                assert r['step']==t and r['covered']==(first[i]<=t).sum()
                assert r['common']==both.sum()
                correct=(probs[i,j]>.5)==truth
                if t:
                    assert np.isclose(correct[first[i]>t].mean(),r['accuracy'])
                    assert np.isclose(correct[both].mean(),r['matched'])
    fig=Figure(figsize=(12,4),tight_layout=True)
    for ax,k,title in zip(fig.subplots(1,3),('coverage','accuracy','matched'),
                          ('Attempted cells','Accuracy on unseen cells','Accuracy on shared unseen cells')):
        for i,name,color in [(0,'Random','#2375b5'),(1,'Active','#008161')]:
            name=modes[i]
            y=np.mean([[r[k] for r in m['records'][2+i::2]] for m in data.values()],axis=0)*100
            ax.plot(CHECKS[1:],y,label=name,color=color,lw=2)
            print(k,name,[(t,round(y[CHECKS.index(t)-1],2)) for t in (100,1000,10000)])
        ax.set(xscale='log',xlabel='Actions (log scale)',ylabel='Six-map mean (%)',title=title,ylim=(0,101))
        ax.grid(alpha=.22)
        ax.legend(loc='lower right')
    fig.savefig(folder/'comparison.png',dpi=130)


if __name__=='__main__':
    import sys
    check('--feedback' in sys.argv)
