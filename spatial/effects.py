"""Replay only RGB observations and anonymous actions to group visual effects."""
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
from .belief import SHIFTS, offset_views

STEPS = (0, 100, 1000, 10000)


def effects(before, after, moves, actions):
    # IDs are lossless RGB equality tokens. Require a unique registration.
    fits = np.stack([
        (offset_views(before.transpose(1,2,0), y,x) ==
         offset_views(after.transpose(1,2,0), -y,-x)).all((0,1))
        for y,x in SHIFTS], axis=1)
    dy,dx = np.asarray(moves)[actions].T
    target = before[np.arange(len(actions)),2+dy,2+dx]
    y,x = np.asarray(SHIFTS)[fits.argmax(1)].T
    # Express observed displacement in the learned action frame.
    index = (1+y*dy+x*dx)*3 + 1+x*dy-y*dx
    return target,index,(fits.sum(1)==1)&(target>=0)


def group(counts):
    z = np.sqrt(counts/counts.sum(1,keepdims=True))
    unique,labels = np.unique(z,axis=0,return_inverse=True)
    if len(unique)>2:
        with threadpool_limits(limits=1):
            candidates = [KMeans(k,n_init=10,random_state=42).fit_predict(z)
                          for k in range(2,min(len(unique),8,len(z)-1)+1)]
            labels = max(candidates,key=lambda v:silhouette_score(z,v))
    return labels.ravel()


def learn(sets,folder):
    dest = folder/'long'
    if not (dest/'summary.json').exists():
        return {}
    runs = json.loads((dest/'summary.json').read_text())
    result = {}
    for policy in ('random','active'):
        result[policy] = {}
        for domain in ('poke','firered'):
            with np.load(folder/domain/'experience.npz') as src:
                moves = []
                for a in range(4):
                    weights = src['posterior'][src['action']==a].sum(0)
                    weights[4] = 0
                    moves.append(SHIFTS[weights.argmax()])
            samples = []
            for region in (1,2,3):
                key = f'{domain}_{region}'
                m = sets[domain][region]
                grid = np.asarray(m['map']).reshape(-1,m['w'])
                windows = np.lib.stride_tricks.sliding_window_view(
                    np.pad(grid,2,constant_values=-1),(5,5)).reshape(-1,5,5)
                with np.load(dest/f'{key}.npz') as data:
                    history = data[policy]
                # Playback adapter uses positions only to render the recorded views.
                path = np.r_[np.ravel_multi_index(runs[key]['start'],grid.shape),history[:,2]]
                views = windows[path]
                a = history[:,0]
                samples.append((*effects(views[:-1],views[1:],moves,a),a))
            frames = result[policy][domain] = {}
            for t in STEPS:
                target,shift,valid,a = [np.concatenate([v[:t] for v in col]) for col in zip(*samples)]
                ids,inv = np.unique(target[valid],return_inverse=True)
                counts = np.zeros((len(ids),4,9),int)
                np.add.at(counts,(inv.ravel(),a[valid],shift[valid]),1)
                labels = group(counts.sum(1)) if len(ids) else []
                frames[t] = {int(i):[int(g),c.tolist()] for i,g,c in zip(ids,labels,counts)}
    (dest/'effects.json').write_text(json.dumps(result,separators=(',',':')))
    return result
