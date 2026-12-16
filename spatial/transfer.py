"""Selective transfer from observed RGB and 3x3 contexts. No labels in retrieval."""
import numpy as np
from scipy.spatial.distance import cdist

LIMITS=[10,20,35]


def local_windows(before,actions,moves):
    # Any adjacent tile has its full 3x3 neighborhood inside the 5x5 view.
    dy,dx=np.asarray(moves)[actions].T
    views=np.lib.stride_tricks.sliding_window_view(before,(3,3),axis=(1,2))
    return views[np.arange(len(actions)),1+dy,1+dx].reshape(-1,9)


def prepare(regions,ids,black):
    windows=[]
    for r in regions:
        grid=np.array(r['grid']).reshape(-1,r['w'])
        w=np.lib.stride_tricks.sliding_window_view(np.pad(grid,1,constant_values=black),(3,3))
        windows.append(w.reshape(-1,9))
    query,inverse=np.unique(np.vstack(windows),axis=0,return_inverse=True)
    tiles=np.frombuffer(b''.join(ids),dtype=np.uint8).reshape(-1,4,4,4,4,3)
    rgb=tiles.mean((2,4)).reshape(-1,48)
    return query,inverse.ravel(),rgb


def codes(distance,passed,valid):
    # 0 means no support, 1/2, 3/4 and 5/6 encode first cutoff and vote.
    band=np.searchsorted(LIMITS,distance)
    values=np.where(valid & (band<len(LIMITS)),1+band*2+passed,0)
    return (values+48).astype('uint8').tobytes().decode('ascii')


def retrieve(query,rgb,views,shifts):
    if not len(views):
        return ['0'*len(rgb),'0'*len(query)]
    centers=np.unique(views[:,4])
    ref,inv=np.unique(views,axis=0,return_inverse=True)
    inv=inv.ravel()
    votes=np.bincount(inv,weights=shifts==7)*2>np.bincount(inv)
    allowed=np.unique(ref)
    distances=(cdist(rgb,rgb[allowed],'cityblock')/48).astype('f')
    visual=distances[:,np.searchsorted(allowed,centers)]
    nearest=visual.argmin(1)
    center_vote=np.array([(shifts[views[:,4]==i]==7).mean()>.5 for i in centers])
    v=codes(visual.min(1),center_vote[nearest],np.ones(len(rgb),bool))
    columns=np.searchsorted(allowed,ref)
    best=np.empty(len(query))
    prediction=np.empty(len(query),bool)
    for i in range(0,len(query),1024):
        q=query[i:i+1024]
        score=.7*distances[q[:,4,None],columns[:,4]]
        for j in (0,1,2,3,5,6,7,8):
            score+=.0375*distances[q[:,j,None],columns[:,j]]
        best[i:i+len(q)]=score.min(1)
        prediction[i:i+len(q)]=votes[score.argmin(1)]
    return [v,codes(best,prediction,(query>=0).all(1))]
