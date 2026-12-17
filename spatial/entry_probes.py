"""Exhaustive held-out simulator probes. No updates to the source model."""
import csv
import json
import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from .entry_clusters import DEST, NAMES, DOMAINS
from .sensors import Simulator, _DELTAS


def probe(env):
    # One trial per legal origin and anonymous action in this deterministic simulator.
    observed = np.full((*env.allowed.shape, 4), -1, dtype=int)
    for start in env.spawns:
        for a, delta in enumerate(_DELTAS[env._keys]):
            dest = start + delta
            if np.any(dest < 0) or np.any(dest >= env.allowed.shape):
                continue
            env.reset(None, start=start)
            env.step(a)
            steps = int(abs(env.pos-start).sum())
            assert steps <= 2 and np.array_equal(env.pos, start+steps*delta)
            observed[tuple(dest)][a] = steps
    return observed


def analyze(domain):
    envs = {r: Simulator(domain, 'test', r, 42) for r in (1,2,3)}
    outcomes = {r: probe(env) for r,env in envs.items()}
    rows = []
    with (DEST/f'{domain}.csv').open() as f:
        for v in csv.DictReader(f):
            r,y,x = NAMES.index(v['map']),int(v['row']),int(v['col'])
            p = [float(v[a]) for a in 'ABCD']
            obs = outcomes[r][y,x].tolist()
            # Zero-radius clustering on fully measured binary vectors only.
            code = sum(b << (3-i) for i,b in enumerate(obs)) if min(obs)>=0 else -1
            rows.append([r,y,x,int(v['rgb_cluster']),int(v['entry_cluster']),code,*p,*obs])
    centers = {v[5]: np.array(v[10:]) for v in rows if v[5]>=0}
    for v in rows:
        obs = np.array(v[10:])
        known = obs>=0
        matches = [k for k,c in centers.items() if np.all(c[known]==obs[known])]
        v.append(matches[0] if known.any() and len(matches)==1 else -1)
    with (DEST/f'{domain}_probes.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['map','row','col','visual','prediction','interaction',*'ABCD',*['observed_'+a for a in 'ABCD'],'compatible_group'])
        w.writerows([[NAMES[r],*v] for r,*v in rows])
    a = np.asarray(rows)
    full = a[a[:,5]>=0]
    scores = []
    partial = a[a[:,14]>=0].copy()
    partial[:,5] = partial[:,14]
    extended = []
    for i,j in ((3,4),(3,5),(4,5)):
        extended.append([float(metric(partial[:,i],partial[:,j])) for metric in
                         (adjusted_mutual_info_score,adjusted_rand_score)])
        scores.append([float(metric(full[:,i],full[:,j])) for metric in
                       (adjusted_mutual_info_score,adjusted_rand_score)])
    acts = _DELTAS[envs[1]._keys].tolist()
    print(domain,len(rows),len(full),np.unique(full[:,5],return_counts=True),scores)
    return dict(rows=rows,scores=scores,extended=extended,actions=acts)


def run():
    data = {d: analyze(d) for d in DOMAINS}
    (DEST/'probes.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    run()
