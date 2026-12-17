"""Action-conditioned spatial attention and single-cell occlusion on frozen trajectories."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import csv
import json
import hashlib
import numpy as np
import torch
from torch import nn
from .sensors import ROOT
from .learner import LocalNet,features
from .belief import SHIFTS

OUT=ROOT/'out'/'versions'
SEEDS=(42,137,271,509,881)
DOMAINS=('poke','firered')


class SceneAttention(LocalNet):
    """Add a content-dependent key to the old learned spatial keys."""
    exclude_origin=False
    def __init__(self):
        super().__init__()
        self.key=nn.Sequential(nn.Linear(24,16),nn.Tanh(),nn.Linear(16,16,bias=False))
        nn.init.zeros_(self.key[-1].weight)

    def forward(self,x,a):
        q=self.action(a)
        values=self.tile(x)
        logits=q@self.position.T+(q[:,None,:]*self.key(values)).sum(2)
        if self.exclude_origin:
            logits[:,12]=-torch.inf
        weights=logits.softmax(-1)
        pooled=(values*weights[:,:,None]).sum(1)
        return self.out(torch.cat([pooled,q],1)),weights


class MovementAttention(SceneAttention):
    """Agent-centered 5x5 field. Exclude the occupied cell before softmax."""
    exclude_origin=True


def train(folder,model,seed,train_data,device,digest,reuse):
    x,a,y=train_data
    path=folder/f'attention_{model.__name__}_{seed}.pt'
    torch.manual_seed(seed)
    net=model().to(device)
    if reuse:
        state=torch.load(path,map_location=device,weights_only=True)
        if state['digest']!=digest:
            raise ValueError('Training data changed')
        net.load_state_dict(state['weights'])
        return net.eval(),state['curve']
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    curve=[]
    # Same minibatches for the two models, including on CPU.
    generator=torch.Generator(device=device).manual_seed(seed)
    for epoch in range(30):
        loss_sum=0.
        for ids in torch.randperm(len(a),device=device,generator=generator).split(128):
            logits,_=net(x[ids],a[ids])
            loss=nn.functional.cross_entropy(logits,y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum+=loss.detach()*len(ids)
        curve.append(float(loss_sum/len(a)))
    torch.save(dict(weights=net.state_dict(),curve=curve,digest=digest),path)
    return net.eval(),curve


def test_data(folder,device):
    rows=[]
    for r in (1,2,3):
        with np.load(folder/f'{r}_zero.npz') as f:
            y=np.array([SHIFTS.index(tuple(v)) for v in f['eval_after']-f['eval_before']],dtype=np.int64)
            rows.append((features(f['before']),f['action'].astype(np.int64),y,np.full(len(y),r),f['prior'].argmax(1)))
    return tuple(torch.as_tensor(np.concatenate(v),device=device) for v in zip(*rows))


@torch.no_grad()
def probe(net,x,a,y,fill,area):
    logits,weights=net(x,a)
    loss=nn.functional.cross_entropy(logits,y,reduction='none')
    hit=(logits.argmax(1)==y).float()
    loss_delta=[]
    drops=[]
    # Eight matched replacements per example. Keep action and test map fixed.
    donor=np.tile(np.arange(len(a)),(8,1))
    rng=np.random.default_rng(131)
    group=(area*4+a).cpu().numpy()
    for g in np.unique(group):
        indices=np.flatnonzero(group==g)
        for row in donor:
            perm=rng.permutation(indices)
            row[perm]=np.roll(perm,1)
    donor=torch.as_tensor(donor,device=x.device)
    replacements=x.repeat(8,1,1)
    perm_loss,perm_drop=[],[]
    for j in range(25):
        masked=x.clone()
        masked[:,j]=fill
        z,_=net(masked,a)
        loss_delta.append(nn.functional.cross_entropy(z,y,reduction='none')-loss)
        drops.append(hit-(z.argmax(1)==y).float())
        replacements[:,j]=x[donor,j].reshape(-1,48)
        z,_=net(replacements,a.repeat(8))
        replacements[:,j]=x[:,j].repeat(8,1)
        nll=nn.functional.cross_entropy(z,y.repeat(8),reduction='none')
        perm_loss.append(nll.view(8,-1).mean(0)-loss)
        perm_drop.append(hit-(z.argmax(1).view(8,-1)==y).float().mean(0))
    return [v.cpu().numpy() for v in (weights,torch.stack(loss_delta,1),torch.stack(drops,1),hit,loss,
                                       torch.stack(perm_loss,1),torch.stack(perm_drop,1))]


def summarize(outputs,test):
    a,y,area,prior=[v.cpu().numpy() for v in test[1:]]
    results=[]
    for r in range(4):
        mask=(area==r) if r else np.ones(len(area),bool)
        record=dict(count=int(mask.sum()),old_knn=float((prior[mask]==y[mask]).mean()))
        for name,(weights,delta,drops,hit,loss,perm_loss,perm_drop) in outputs.items():
            def mean(arr,idx=mask):
                return float(arr[idx].mean())
            actions=[]
            for k in range(4):
                ids=mask&(a==k)
                actions.append(dict(n=int(ids.sum()),accuracy=mean(hit,ids),
                    weights=weights[ids].mean(0).tolist(),spread=weights[ids].std(0).tolist(),
                    swapLoss=perm_loss[ids].mean(0).tolist(),swapDrop=perm_drop[ids].mean(0).tolist(),
                    loss=delta[ids].mean(0).tolist(),drop=drops[ids].mean(0).tolist()))
            record[name]=dict(accuracy=mean(hit),nll=mean(loss),actions=actions,
                              moved=mean(hit,mask&(y!=4)),still=mean(hit,mask&(y==4)))
        results.append(record)
    return results


def run(reuse=False):
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',device,flush=True)
    torch.use_deterministic_algorithms(True)
    result={}
    for domain in DOMAINS:
        folder=OUT/domain
        source=folder/'experience.npz'
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(source) as f:
            train_data=tuple(torch.as_tensor(v,device=device) for v in
                             (features(f['before']),f['action'],f['posterior'].astype('f')))
        test=test_data(folder,device)
        fill=train_data[0].mean((0,1))
        result[domain]={}
        for seed in SEEDS:
            outputs={}
            curves={}
            for key,cls in [('fixed',LocalNet),('scene',SceneAttention)]:
                net,curves[key]=train(folder,cls,seed,train_data,device,digest,reuse)
                outputs[key]=probe(net,*test[:3],fill,test[3])
            rows=summarize(outputs,test)
            result[domain][seed]=dict(rows=rows,curves=curves)
            print(domain,seed,rows[0]['fixed']['accuracy'],rows[0]['scene']['accuracy'],flush=True)
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    (dest/'attention.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
    with (dest/'attention.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('domain seed region model n accuracy moved still nll original_knn'.split())
        for domain,runs in result.items():
            for seed,run in runs.items():
                for r,row in enumerate(run['rows']):
                    for key in ('fixed','scene'):
                        writer.writerow([domain,seed,r,key,row['count'],*[row[key][k] for k in
                                        ('accuracy','moved','still','nll')],row['old_knn']])


if __name__=='__main__':
    import sys
    run('--reuse' in sys.argv)
