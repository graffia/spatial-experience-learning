import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.mpl'))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .sensors import Simulator, ROOT
from .belief import Belief, SHIFTS
from .learner import Explorer, fit

SPLITS = {'firered':(0,[1,2,3]),'poke':(0,[1,2,3])}


def collect(env,count,steps,seed,file):
    rng = np.random.default_rng(seed+100)
    prior = np.ones(len(SHIFTS))/len(SHIFTS)
    records = []
    while len(records)<count:
        initial = env.reset(rng)
        before = env.observe()
        loc = Belief(initial,before)
        for t in range(steps):
            a = int(rng.integers(4))
            loc.predict(prior)
            terminal = env.step(a)
            after = env.observe()
            posterior = loc.update(before,after,prior)
            records.append((before,a,after,posterior,t==0))
            before = after
            if terminal or len(records)==count:
                break
    np.savez_compressed(file,initial=initial,seed=seed,
                        **dict(zip(('before','action','after','posterior','reset'),
                                   map(np.stack,zip(*records)))))


def location_stats(belief,true_pos):
    estimate = np.unravel_index(belief.argmax(),belief.shape)
    return (int(np.array_equal(estimate,true_pos)),float(belief[tuple(true_pos)]),
            float(-(belief*np.log2(belief.clip(1e-300))).sum()))


def evaluate(env,trained,args,idx,online,path,paired=False,context=False):
    rng = np.random.default_rng(args.seed+1000+idx)
    agent = Explorer(trained,args.steps*args.episodes,context=context)
    rows,trace = [],[]
    starts = [None]*args.episodes
    if paired:
        pairs = env.ambiguous_pairs()
        if not pairs:
            raise ValueError('No identical pairs in this region')
        rng.shuffle(pairs)
        starts = [pos for pair in pairs[:min(5,args.episodes)] for pos in pair]
    for ep,start_pos in enumerate(starts):
        if paired:
            rng = np.random.default_rng([args.seed,idx,ep//2,2026])
        initial = env.reset(rng,start_pos)
        before = env.observe()
        loc = Belief(initial,before)
        first = loc.belief.copy()
        start = env.pos.copy()
        for t in range(1,args.steps+1):
            a = int(rng.integers(4))
            prior,nearest,similarity,x = agent.predict(before,a)
            forecast = loc.predict(prior)
            predicted = loc.expected_view(forecast,loc.rgb)
            static = loc.expected_view(forecast,initial)
            old = env.pos.copy()
            terminal = env.step(a)
            after = env.observe()
            posterior = loc.update(before,after,prior)
            # Only the evaluator uses the actual pose, after all predictions.
            truth = tuple(env.pos-old)
            hit,mass,entropy = location_stats(loc.belief,env.pos)
            rows.append(dict(episode=ep,step=t,action='ABCD'[a],bank=agent.n,
                             nearest=nearest,similarity=similarity,
                             initial_hit=location_stats(first,start)[0],
                             single_hit=location_stats(loc.single,env.pos)[0],
                             location_hit=hit,true_mass=mass,entropy=entropy,
                             motion_hit=int(SHIFTS[prior.argmax()]==truth),
                             moved=int(truth!=(0,0)),view_hit=int(np.array_equal(predicted,after)),
                             static_view_hit=int(np.array_equal(static,after)),
                             view_mae=float(np.abs(predicted.astype(np.int16)-after).mean())))
            trace.append((ep,t,before,after,a,prior,posterior,loc.belief.astype('f'),
                          old,env.pos.copy(),predicted,first.astype('f')))
            if online:
                agent.add(x,a,posterior)
            before = after
            if terminal:
                break
    with path.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    keys = 'episode step before after action prior posterior belief eval_before eval_after predicted initial_belief'
    np.savez_compressed(path.with_suffix('.npz'),initial=initial,
                        **dict(zip(keys.split(),map(np.stack,zip(*trace)))))
    def mean(key,seq):
        return float(np.mean([r[key] for r in seq])) if seq else None
    stats = {k:mean(k,rows) for k in ('single_hit','location_hit','true_mass','entropy',
                                      'motion_hit','moved','view_hit','static_view_hit','view_mae')}
    snapshots = {str(t):mean('location_hit',[r for r in rows if r['step']==t])
                 for t in (1,3,5,10,args.steps) if t<=args.steps}
    snapshots['0'] = mean('initial_hit',[r for r in rows if r['step']==1])
    return dict(region=idx,online=online,count=len(rows),by_step=snapshots,**stats)


def run(args):
    torch.set_num_threads(2)
    device = args.device
    if device=='auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for domain in SPLITS if args.domain=='both' else [args.domain]:
        folder = args.out/domain
        folder.mkdir(exist_ok=True,parents=True)
        train,tests = SPLITS[domain]
        def simulator(split,index):
            return Simulator(domain,split,index,args.seed,args.poke_dir,args.source)
        env = simulator('train',train)
        file = folder/'experience.npz'
        if not args.reuse:
            print('Collecting',domain,flush=True)
            collect(env,args.count,args.steps,args.seed,file)
        with np.load(file) as saved:
            if saved['seed']!=args.seed or not np.array_equal(saved['initial'],env._start):
                raise ValueError('Map or action seed changed')
        print('Fitting/loading',domain,device,flush=True)
        trained = fit(folder,device,args.seed,args.epochs,args.reuse)
        results = []
        directions = {}
        for a in range(4):
            targets = trained[3][trained[2]==a]
            if len(targets):
                directions['ABCD'[a]] = (targets.mean(0) @ np.array(SHIFTS)).tolist()
        for i in tests:
            test = simulator('test',i)
            if np.array_equal(test._start,env._start):
                raise ValueError('Train/test overlap')
            for online in (False,True):
                path = folder/f"{i}_{'online' if online else 'zero'}"
                stats = evaluate(test,trained,args,i,online,path)
                results.append(stats)
                print(domain,path.name,'location %.3f motion %.3f view %.3f'%(
                    stats['location_hit'],stats['motion_hit'],stats['view_hit']),flush=True)
            if args.paired and test.ambiguous_pairs():
                pair_stats = evaluate(test,trained,args,i,False,folder/f'{i}_paired',paired=True)
                (folder/f'{i}_paired.json').write_text(json.dumps(pair_stats,indent=2))
        report = dict(config=vars(args),device=device,train=train,training_size=len(trained[2]),
                      offsets=SHIFTS,estimated_dy_dx=directions,results=results)
        (folder/'summary.json').write_text(json.dumps(report,indent=2,default=str))
    if args.transfer:
        for domain in SPLITS:
            source = 'poke' if domain=='firered' else 'firered'
            trained = fit(args.out/source,device,args.seed,args.epochs,True)
            folder = args.out/domain
            results, contextual = [], []
            for i in SPLITS[domain][1]:
                test = Simulator(domain,'test',i,args.seed,args.poke_dir,args.source)
                results.append(evaluate(test,trained,args,i,False,folder/f'{i}_transfer'))
                contextual.append(evaluate(test,trained,args,i,False,folder/f'{i}_context',context=True))
            (folder/'context.json').write_text(json.dumps(dict(source=source,results=contextual),indent=2))
            (folder/'transfer.json').write_text(json.dumps(dict(source=source,results=results),
                                                          indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--domain',choices=['both',*SPLITS],default='both')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--out',type=Path,default=ROOT/'out'/'versions')
    p.add_argument('--poke-dir',type=Path,default=ROOT.parent/'poke')
    p.add_argument('--source',type=Path)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--transfer',action='store_true')
    p.add_argument('--paired',action='store_true')
    for k,v in dict(count=2000,steps=30,episodes=10,epochs=30,seed=42).items():
        p.add_argument('--'+k,type=int,default=v)
    args = p.parse_args()
    if args.transfer and args.domain!='both':
        p.error('--transfer requires --domain both')
    if min(args.count,args.steps,args.episodes,args.epochs)<1 or args.seed<0:
        p.error('Sizes must be positive and seed nonnegative')
    with threadpool_limits(limits=1,user_api='blas'):
        run(args)

