"""Frozen movement net, visual Bayes localization and online route planning."""
import csv
import hashlib
import heapq
import json
from collections import deque
import numpy as np
import torch
from scipy.ndimage import label
from .attention import SceneAttention, OUT, SEEDS
from .belief import SHIFTS
from .learner import features
from .sensors import ROOT, Simulator, _DELTAS


def scenario(domain,region):
    # Construct a static benchmark, not a ROM route with warp events.
    env=Simulator(domain,'test',region or 2)
    if region==0:
        h,w=env.allowed.shape
        board=np.zeros((4*h,w,16,16,3),np.uint8)
        allowed=np.zeros((4*h,w),bool)
        for r,y in [(1,0),(2,2*h),(3,3*h)]:
            part=Simulator(domain,'test',r)
            height,width=part.allowed.shape
            x=(w-width)//2
            board[y:y+height,x:x+width]=part.board
            allowed[y:y+height,x:x+width]=part.allowed
        env._start=env.board=board
        env.allowed=allowed
    allowed=env.allowed
    components,_=label(allowed)
    south=np.argwhere(allowed)[-1,0]
    choices=np.flatnonzero(allowed[south])
    x=min(choices,key=lambda c:abs(c-allowed.shape[1]//2))
    start=(int(south),int(x))
    component=components==components[start]
    north=np.argwhere(component)[0,0]
    goal=(int(north),int(min(np.flatnonzero(component[north]),key=lambda c:abs(c-x))))
    return env,start,goal


def shortest(allowed,start,goal):
    queue=deque([(start,0)])
    seen={start}
    while queue:
        p,n=queue.popleft()
        if p==goal:
            return n
        for dy,dx in _DELTAS:
            q=p[0]+dy,p[1]+dx
            if q not in seen and 0<=q[0]<allowed.shape[0] and 0<=q[1]<allowed.shape[1] and allowed[q]:
                seen.add(q)
                queue.append((q,n+1))
    raise ValueError('No connected route')


def training(folder):
    with np.load(folder/'experience.npz') as f:
        actions=f['action']
        post=f['posterior']
        moves=[]
        for a in range(4):
            mass=post[actions==a].sum(0)
            mass[4]=0
            moves.append(SHIFTS[mass.argmax()])
    if len(set(moves))!=4 or any(abs(y)+abs(x)!=1 for y,x in moves):
        raise ValueError('Did not learn four distinct adjacent offsets')
    return moves


class Navigator:
    """No simulator, mask, start coordinates or movement feedback as inputs."""
    def __init__(self,board,goal,moves,model):
        self.moves=moves
        self.model=model
        self.h,self.w=board.shape[:2]
        self.goal=goal[0]*self.w+goal[1]
        self.vocab={bytes(768):0}
        grid=self.encode(board)
        self.grid=grid.ravel()
        patches=np.lib.stride_tricks.sliding_window_view(np.pad(grid,2),(5,5))
        self.lookup={}
        for i,v in enumerate(patches.reshape(-1,25)):
            self.lookup.setdefault(v.tobytes(),[]).append(i)
        self.neighbors=[]
        self.heuristic=[]
        for i in range(len(self.grid)):
            y,x=divmod(i,self.w)
            self.heuristic.append(abs(y-goal[0])+abs(x-goal[1]))
            self.neighbors.append([(y+dy)*self.w+x+dx if 0<=y+dy<self.h and 0<=x+dx<self.w else -1 for dy,dx in moves])
        self.belief={}
        self.confirmed={}
        self.samples={}
        self.forecasts={}
        self.rng=np.random.default_rng(42)

    def encode(self,view):
        return np.array([self.vocab.setdefault(t.tobytes(),len(self.vocab))
                         for t in view.reshape(-1,16,16,3)],dtype=np.int32).reshape(view.shape[:2])

    def locate(self,view,action=None):
        candidates=self.lookup[self.encode(view).tobytes()]
        self.matches=len(candidates)
        weights={}
        if action is not None:
            p=self.probs[action]
            for old,weight in self.belief.items():
                v=self.neighbors[old][action]
                prob=float(self.confirmed[v]) if v in self.confirmed else p
                if v<0:
                    prob=0.
                if v in candidates and prob>0:
                    weights[v]=weights.get(v,0)+weight*prob
                if old in candidates and prob<1:
                    weights[old]=weights.get(old,0)+weight*(1-prob)
        if not weights:
            weights=dict.fromkeys(candidates,1.)
        total=sum(weights.values())
        if action is not None and len(self.belief)==len(weights)==1:
            old=next(iter(self.belief))
            v=self.neighbors[old][action]
            q=next(iter(weights))
            if v>=0 and q in (old,v) and v not in self.confirmed:
                self.confirmed[v]=q==v
                counts=self.samples.setdefault(self.grid[v],[0,0])
                counts[int(q==v)]+=1
        self.belief={i:w/total for i,w in weights.items()}
        self.pos=max(self.belief,key=self.belief.get)
        if len(weights)==1:
            self.confirmed[self.pos]=True
        return self.pos

    @torch.no_grad()
    def choose(self,view):
        # Predict all four outcomes using only the current local input.
        x=torch.from_numpy(features(view[None])).expand(4,-1,-1)
        logits,_=self.model(x,torch.arange(4))
        dist=logits.softmax(1).numpy()
        self.probs=[]
        for a,m in enumerate(self.moves):
            p=dist[a,SHIFTS.index(m)]
            self.probs.append(float((p+.01)/(p+dist[a,4]+.02)))
        if self.pos==self.goal and len(self.belief)==1:
            return None
        if len(self.belief)>1:
            return int(self.rng.integers(4))
        # A* on RGB layout. Confirmed obstacles are learned only from attempted actions.
        start=self.pos
        # Retain edge predictions when moving away to avoid oscillating costs.
        self.forecasts[start]=[2*(1-p) for p in self.probs]
        queue=[(0,0.,start,-1)]
        cost={start:0.}
        risk={code:4*(b+1)/(b+m+2) for code,(b,m) in self.samples.items()}
        while queue:
            _,g,u,first=heapq.heappop(queue)
            if g>cost[u]:
                continue
            if u==self.goal:
                return first
            for a,v in enumerate(self.neighbors[u]):
                if v<0 or self.confirmed.get(v) is False:
                    continue
                penalty=0 if v in self.confirmed else risk.get(self.grid[v],2.)
                if u in self.forecasts and v not in self.confirmed:
                    penalty=.5*penalty+self.forecasts[u][a]
                new=g+1+penalty
                if new<cost.get(v,float('inf')):
                    cost[v]=new
                    heapq.heappush(queue,(new+self.heuristic[v],new,v,a if first<0 else first))
        return None


def trial(env,start,goal,moves,net,budget=2000):
    board=env.reset(None,np.array(start))
    agent=Navigator(board,goal,moves,net)
    trace=[]
    action=None
    for t in range(budget+1):
        view=env.observe()
        estimated=agent.locate(view,action)
        y,x=divmod(estimated,agent.w)
        # Evaluator only: never pass truth or collision flags back to the agent.
        real=env.pos.tolist()
        collision=bool(t and real==trace[-1]['actual'])
        target=None if action is None else (np.array(trace[-1]['actual'])+_DELTAS[env._keys[action]]).tolist()
        trace.append(dict(matches=agent.matches,target=target,actual=real,estimate=[y,x],action=action,collision=collision,
                          confidence=round(agent.belief[estimated],6),candidates=len(agent.belief),
                          predicted=None if action is None else round(agent.probs[action],5)))
        if t==budget:
            break
        action=agent.choose(view)
        if action is None:
            break
        env.step(action)
    errors=[abs(r['actual'][0]-r['estimate'][0])+abs(r['actual'][1]-r['estimate'][1]) for r in trace]
    return dict(steps=t,collisions=sum(v['collision'] for v in trace),reached=real==list(goal),
                accuracy=errors.count(0)/len(errors),mae=float(np.mean(errors)),trace=trace)


def run():
    torch.set_num_threads(1)
    results={}
    for domain in ('poke','firered'):
        folder=OUT/domain
        moves=training(folder)
        digest=hashlib.sha256((folder/'experience.npz').read_bytes()).hexdigest()
        for region in (0,3,2,1):
            env,start,goal=scenario(domain,region)
            route=dict(start=start,goal=goal,shortest=shortest(env.allowed,start,goal),runs={})
            results[f'{domain}_{region}']=route
            for seed in SEEDS:
                state=torch.load(folder/f'attention_SceneAttention_{seed}.pt',map_location='cpu',weights_only=True)
                assert state['digest']==digest
                net=SceneAttention()
                net.load_state_dict(state['weights'])
                rec=trial(env,start,goal,moves,net.eval())
                route['runs'][seed]=rec
                print(domain,region,seed,route['shortest'],rec['steps'],rec['collisions'],rec['accuracy'],rec['reached'],flush=True)
    save_results(results)


def score_navigation(trace):
    """Use pre-action probabilities. A probe is a first attempt with uncertain movement."""
    known={tuple(trace[0]['actual'])}
    actions=trace[1:]
    for i,row in enumerate(trace):
        row['location_error']=sum(abs(x-y) for x,y in zip(row['estimate'],row['actual']))
        if not i:
            row['action_error']=row['unexpected']=row['probe']=None
            continue
        p=row['predicted']
        target=tuple(row['target'])
        row['action_error']=(p>=.5)==row['collision']
        row['unexpected']=p>=.8 and row['collision']
        row['probe']=target not in known and .3<=p<=.7
        known.add(target)
    return dict(action_error_rate=sum(r['action_error'] for r in actions)/len(actions) if actions else None,
                unexpected_collisions=sum(r['unexpected'] for r in actions),
                probes=sum(r['probe'] for r in actions))


def save_results(results):
    for route in results.values():
        for record in route['runs'].values():
            record.update(score_navigation(record['trace']))
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    (dest/'navigation.json').write_text(json.dumps(results,separators=(',',':')))
    with (dest/'navigation.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('route seed shortest steps collisions reached accuracy mae action_error_rate unexpected_collisions probes'.split())
        for key,r in results.items():
            for seed,v in r['runs'].items():
                writer.writerow([key,seed,r['shortest'],*[v[k] for k in ('steps','collisions','reached','accuracy','mae','action_error_rate','unexpected_collisions','probes')]])


if __name__=='__main__':
    run()
