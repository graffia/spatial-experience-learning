"""Self-supervised action attention plus an episodic nearest-neighbour memory."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from .belief import SHIFTS


def features(views):
    # Keep 0..255 intensities. Represent each tile by a 4x4 RGB thumbnail.
    n,_,_,s,_,_ = views.shape
    if s==1:
        views = np.broadcast_to(views,(n,5,5,4,4,3))
    else:
        views = views.reshape(n,5,5,4,4,4,4,3).mean(axis=(4,6))
    return views.reshape(n,25,48).astype(np.float32)


class LocalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.tile = nn.Sequential(nn.Linear(48,48),nn.ReLU(),nn.Linear(48,24))
        self.action = nn.Embedding(4,16)
        self.position = nn.Parameter(torch.randn(25,16)*.1)
        self.out = nn.Sequential(nn.Linear(40,64),nn.ReLU(),nn.Linear(64,len(SHIFTS)))

    def forward(self,x,a):
        q = self.action(a)
        weights = (q @ self.position.T).softmax(-1)
        context = (weights[:,:,None]*self.tile(x)).sum(1)
        return self.out(torch.cat([context,q],1)),weights


def fit(folder, device, seed, epochs, reuse):
    source = folder/'experience.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as data:
        x = features(data['before'])
        a = data['action']
        target = data['posterior'].astype(np.float32)
    torch.manual_seed(seed)
    net = LocalNet().to(device)
    path = folder/'local.pt'
    if reuse:
        ckpt = torch.load(path,map_location=device,weights_only=True)
        if ckpt['digest']!=digest or ckpt['seed']!=seed:
            raise ValueError('Training memory or anonymous action seed changed')
        net.load_state_dict(ckpt['weights'])
    else:
        tx,ta,ty = [torch.as_tensor(v,device=device) for v in (x,a,target)]
        opt = torch.optim.Adam(net.parameters(),lr=.004)
        curve = []
        for _ in range(epochs):
            total = 0
            for ids in torch.randperm(len(a),device=device).split(128):
                logits,_ = net(tx[ids],ta[ids])
                loss = nn.functional.cross_entropy(logits,ty[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()*len(ids)
            curve.append(total/len(a))
        torch.save(dict(weights=net.state_dict(),digest=digest,seed=seed),path)
        np.savetxt(folder/'loss.csv',curve,header='cross_entropy',comments='')
        from matplotlib.figure import Figure
        fig = Figure(figsize=(6,4),tight_layout=True)
        ax = fig.subplots()
        ax.plot(range(1,len(curve)+1),curve)
        ax.set(xlabel='Epoch',ylabel='Cross entropy',title='Anonymous action prediction')
        fig.savefig(folder/'loss.png')
    net.eval()
    with torch.no_grad():
        logits,w = net(torch.as_tensor(x,device=device),torch.as_tensor(a,device=device))
        np.save(folder/'attention.npy',torch.softmax(net.action.weight@net.position.T,-1).cpu().numpy().reshape(4,5,5))
    return net,x,a,target


def surroundings(x, target):
    """Compare the layout relative to the occupied tile and attempted destination."""
    center = np.abs(x-x[:,12:13]).mean(axis=2)
    around = np.abs(x-x[:,target:target+1]).mean(axis=2)
    return np.concatenate((center,around),axis=1)


class Explorer:
    def __init__(self,trained,capacity,context=False):
        self.net,x,a,y = trained
        self.device = next(self.net.parameters()).device
        self.n = len(a)
        self.x = np.empty((self.n+capacity,25,48),np.float32)
        self.a = np.empty(len(self.x),int)
        self.y = np.empty((len(self.x),len(SHIFTS)))
        self.x[:self.n],self.a[:self.n],self.y[:self.n] = x,a,y
        self.context = {}
        if context:
            for key in np.unique(a):
                ids = np.flatnonzero(a==key)
                mass = y[ids].sum(0)
                mass[SHIFTS.index((0,0))] = 0
                if mass.max()<=0:
                    continue
                dy,dx = SHIFTS[mass.argmax()]
                target = 12+5*dy+dx
                self.context[key] = target,surroundings(x[ids],target)

    @torch.no_grad()
    def predict(self,obs,action):
        x = features(obs[None])[0]
        logits,w = self.net(torch.as_tensor(x[None],device=self.device),
                            torch.tensor([action],device=self.device))
        prior = logits.softmax(-1)[0].cpu().numpy()
        ids = np.flatnonzero(self.a[:self.n]==action)
        if not len(ids):
            return prior,-1,0.,x
        distance = np.mean(np.abs(self.x[ids]-x),axis=2) @ w[0].cpu().numpy()
        if action in self.context:
            target,history = self.context[action]
            query = surroundings(x[None],target)
            env = np.abs(history-query).mean(axis=1)
            local = np.abs(history[:,target]-query[0,target])
            distance = .25*distance+.40*env+.35*local
        order = np.argsort(distance,kind='stable')[:5]
        votes = 1/(1+distance[order])
        knn = np.average(self.y[ids[order]],axis=0,weights=votes)
        weight = .5
        return (1-weight)*prior+weight*knn,int(ids[order[0]]),float(votes[0]),x

    def add(self,x,a,posterior):
        if a in self.context:
            target,history = self.context[a]
            self.context[a] = target,np.vstack([history,surroundings(x[None],target)])
        self.x[self.n],self.a[self.n],self.y[self.n] = x,a,posterior
        self.n += 1
