"""Prefix-only random exploration. Transfer uses no target interactions."""
import base64
import csv
import json
import os
import tempfile
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scipy.spatial.distance import cdist
from .attention import train, SceneAttention, MovementAttention, OUT, DOMAINS
from .belief import SHIFTS
from .learner import features
from .embeddings import texture
from .world_eval import layouts,red
from .sensors import ROOT

DEST=ROOT/'results'
STEPS=[0,50,100,200,300,500,750,1000,1250,1500,1750,2000]
METHODS=['exact','invariant','texture','context','attention','uniform_context','learned_context','scene_context']


def overlay(p):
    # Compare in the native precision so values exactly on either boundary abstain.
    return (p>.8).astype('u1')+2*(p<.2).astype('u1')


def pack(z):
    return base64.b64encode(np.packbits(np.stack([z==1,z==2]),axis=1)).decode()


def world(domain,vocab):
    meta=json.loads((DEST/'world.json').read_text())[domain]['regions']
    views=[]
    pos=[]
    truth=[]
    area=[]
    locations=[]
    for j,(name,(tiles,mask,bad)) in enumerate(red() if domain=='poke' else layouts()):
        h,w=mask.shape
        assert name==meta[j]['name'] and w==meta[j]['w']
        assert np.array_equal(mask.ravel(),np.frombuffer(meta[j]['truth'].encode(),'u1')==49)
        grid=np.array([vocab.setdefault(t.tobytes(),len(vocab)) for t in tiles.reshape(-1,16,16,3)],'i').reshape(h,w)
        grid[bad]=-1
        views.append(np.lib.stride_tricks.sliding_window_view(np.pad(grid,2),(5,5)).reshape(-1,25))
        pos.append(grid.ravel())
        truth.append(mask.ravel())
        area.append(np.full(grid.size,j))
        if name=='PewterCity':
            train_idx=j
        locations.append((h,w))
    return dict(view=np.vstack(views),tile=np.concatenate(pos),truth=np.concatenate(truth),
                area=np.concatenate(area),source=train_idx,shapes=locations)


def keys(tiles):
    bank={}
    def code(key):
        return bank.setdefault(key,len(bank))
    result=[]
    for t in tiles:
        canonical=min(m.tobytes() for k in range(4) for m in (np.rot90(t,k),np.rot90(t,k)[:,::-1]))
        hist=np.bincount(((t//64)@[16,4,1]).ravel(),minlength=64)
        result.append([code(canonical),code(tuple((hist+8)//16)),code(int(np.sqrt((t.sum(2)<360).sum())))])
    return np.asarray(result)


def invariant(ids,y,groups):
    counts=[]
    for g in groups.T:
        n=np.bincount(g[ids],minlength=g.max()+1)[g]
        s=np.bincount(g[ids],weights=y,minlength=g.max()+1)[g]
        counts.append((n,s))
    (n,s),(hn,hs),(dn,ds)=counts
    other=hn-n
    extra=np.where(n<4,np.minimum(3,other),0)
    return np.where(n>0,(1+s+extra*(hs-s)/np.maximum(1,other))/(2+n+extra),
                    np.where(hn>0,(hs+2)/(hn+4),np.clip((ds+1)/(dn+2),.3,.7)))


def experience(domain,vocab,training):
    with np.load(OUT/domain/'experience.npz') as f:
        before=f['before']
        a=f['action']
        posterior=f['posterior'].astype('f')
    # Derive directions from the first checkpoint only. Earlier frame 0 abstains.
    moves=[]
    for k in range(4):
        mass=posterior[:50][a[:50]==k].sum(0)
        mass[4]=0
        moves.append(SHIFTS[mass.argmax()])
    assert len(set(moves))==4 and all(abs(y)+abs(x)==1 for y,x in moves)
    frames=training[domain]['frames']
    first=set(training[domain]['first'][1])
    refs=[]
    origins=[]
    for t,action in enumerate(a,1):
        assert frames[t][2]==action
        if t not in first:
            continue
        dy,dx=moves[action]
        origins.append([vocab[tile.tobytes()] for tile in before[t-1].reshape(-1,16,16,3)])
        patch=before[t-1,1+dy:4+dy,1+dx:4+dx]
        ids=[vocab[tile.tobytes()] for tile in patch.reshape(-1,16,16,3)]
        passed=int(frames[t][4]==frames[t-1][4])
        refs.append([t,passed,*ids])
    return np.array(refs),moves,(features(before),a,posterior),np.asarray(origins)


def make_kernel(tiles,refs):
    # Texture distances retain local edge pattern; RGB thumbnails break ties.
    used=np.unique(refs)
    desc=texture(tiles)
    edge=cdist(desc,desc[used],'cityblock')/desc.shape[1]
    rgb=tiles.reshape(-1,4,4,4,4,3).mean((2,4)).reshape(-1,48)
    color=cdist(rgb,rgb[used],'cityblock')/48
    return (.8*edge+.2*color/100).astype('f'),used,rgb.astype('f')


def prepare_context(world,refs,dist,used,device):
    query,inv=np.unique(world['view'][:,[6,7,8,11,12,13,16,17,18]],axis=0,return_inverse=True)
    columns=np.searchsorted(used,refs)
    d=torch.as_tensor(dist,device=device)
    q=torch.as_tensor(query,device=device,dtype=torch.long)
    c=torch.as_tensor(columns,device=device,dtype=torch.long)
    mat=torch.empty((len(q),len(c)),device=device)
    for rows,out in zip(q.split(4096),mat.split(4096)):
        out.copy_(d[rows[:,4,None],c[:,4]]*.7)
        for j in (0,1,2,3,5,6,7,8):
            out.add_(d[rows[:,j,None],c[:,j]],alpha=.0375)
    mat.div_(.20).square_().neg_().exp_()
    return mat,inv.ravel(),(query>=0).all(1)


def weighted(k,y):
    # Seven strongest individual contacts. Low support shrinks back to p=.5.
    k=k[:,:len(y)]
    return votes(k,y).cpu().numpy()


def votes(k,y):
    v,i=k.topk(min(7,len(y)),dim=1)
    return ((1+(v*y[i]).sum(1))/(2+v.sum(1)))


@torch.no_grad()
def neural(net,m,moves,rgb,device):
    # Predict from each adjacent origin looking into a target. No collision mask.
    x=torch.as_tensor(rgb,device=device)
    values=net.tile(x)
    keys=net.key(values)
    act=net.action.weight
    scores=keys@act.T
    pos=act@net.position.T
    result=[]
    for view in torch.as_tensor(m['view'],device=device,dtype=torch.long).split(8192):
        out=[]
        for a,move in enumerate(moves):
            w=(scores[:,a][view]+pos[a]).softmax(-1)
            context=torch.bmm(w.unsqueeze(1),values[view]).squeeze(1)
            z=net.out(torch.cat([context,act[a].expand(len(view),-1)],1))
            out.append((z[:,SHIFTS.index(move)]-z[:,4]).sigmoid())
        result.append(torch.stack(out,1).cpu().numpy())
    raw=np.vstack(result)
    return destination_mean(raw,m,moves)


def destination_mean(raw,m,moves):
    p=np.zeros(len(raw))
    n=np.zeros(len(raw))
    start=0
    for h,w in m['shapes']:
        end=start+h*w
        for a,(dy,dx) in enumerate(moves):
            yy,xx=np.indices((h,w))
            ok=(yy+dy>=0)&(yy+dy<h)&(xx+dx>=0)&(xx+dx<w)
            ok &= (m['view'][start:end]>=0).all(1).reshape(h,w)
            dest=start+(yy[ok]+dy)*w+xx[ok]+dx
            p[dest]+=raw[start:end,a][ok.ravel()]
            n[dest]+=1
        start=end
    return np.divide(p,n,out=np.full(len(n),.5),where=n>0)


def origin_queries(m):
    views,lookup=np.unique(m['view'],axis=0,return_inverse=True)
    return views,lookup.ravel()


@torch.no_grad()
def movement_knn(net,scene,queries,m,moves,rgb,dist,columns,actions,labels):
    """Compare aligned pre-action views for the same anonymous action."""
    views,lookup=queries
    device=dist.device
    images=torch.as_tensor(rgb,device=device)
    result=torch.full((len(views),4,3),.5,device=device)
    means=[]
    masked_means=[]
    for a in range(4):
        ids=np.flatnonzero(actions==a)
        if not len(ids):
            means.append(None)
            masked_means.append(None)
            continue
        ref=columns[ids]
        y=labels[ids]
        total=torch.zeros(25,device=device,dtype=torch.float64)
        masked_total=torch.zeros_like(total)
        count=0
        for start in range(0,len(views),4096):
            q=torch.as_tensor(views[start:start+4096],device=device,dtype=torch.long)
            act=torch.full((len(q),),a,device=device,dtype=torch.long)
            _,masked=net(images[q],act)
            _,weights=scene(images[q],act)
            valid=(q>=0).all(1)
            masked_total+=masked[valid].sum(0,dtype=torch.float64)
            total+=weights[valid].sum(0,dtype=torch.float64)
            count+=int(valid.sum())
            learned=torch.zeros((len(q),len(ref)),device=device)
            uniform=torch.zeros_like(learned)
            restricted=torch.zeros_like(learned)
            for j in range(25):
                delta=dist[q[:,j,None],ref[:,j]]
                learned.addcmul_(delta,weights[:,j,None])
                if j==12:
                    continue
                restricted.addcmul_(delta,masked[:,j,None])
                uniform.add_(delta,alpha=1/24)
            for k,d in enumerate((uniform,restricted,learned)):
                kernel=d.div_(.20).square_().neg_().exp_()
                result[start:start+len(q),a,k]=votes(kernel,y)
        means.append((total/count).tolist())
        masked_means.append((masked_total/count).tolist())
    raw=result.cpu().numpy()[lookup]
    return [destination_mean(raw[:,:,k],m,moves) for k in range(3)],means,masked_means


def score(z,truth,unknown):
    covered=z!=0
    correct=(z==1)==truth
    def rate(mask):
        return float(correct[mask].mean()) if mask.any() else None
    return [int(covered.sum()),rate(covered),int((covered&unknown).sum()),rate(covered&unknown),
            int((~truth&(z==1)).sum())]


def run():
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.use_deterministic_algorithms(True)
    bank={bytes(768):0}
    worlds={d:world(d,bank) for d in DOMAINS}
    tiles=np.frombuffer(b''.join(bank),dtype='u1').reshape(-1,16,16,3)
    training=json.loads((DEST/'training_coverage.json').read_text())
    groups=keys(tiles)
    payload=dict(steps=STEPS,methods=METHODS,runs={},maps={})
    for domain,m in worlds.items():
        colors=tiles.mean((1,2)).astype('u1')
        payload['maps'][domain]=dict(source=m['source'],colors=base64.b64encode(colors[m['tile']].tobytes()).decode())
    queries={d:origin_queries(m) for d,m in worlds.items()}
    payload["scene_weights"]={}
    payload["movement_weights"]={}
    rows=[]
    for source in DOMAINS:
        refs,moves,inputs,origins=experience(source,bank,training)
        dist,used,rgb=make_kernel(tiles,refs[:,2:])
        full_dist,full_used,_=make_kernel(tiles,origins)
        distances=torch.as_tensor(full_dist,device=device)
        columns=torch.as_tensor(np.searchsorted(full_used,origins),device=device)
        tex=torch.as_tensor(np.exp(-(dist[:,np.searchsorted(used,refs[:,6])]/.20)**2),device=device)
        ctx={d:prepare_context(m,refs[:,2:],dist,used,device) for d,m in worlds.items()}
        for target in DOMAINS:
            payload['runs'][source+'_'+target]=[]
            payload['scene_weights'][source+'_'+target]=[None]
            payload['movement_weights'][source+'_'+target]=[None]
        for t in STEPS:
            print(source,t,flush=True)
            if t:
                td=tuple(torch.as_tensor(v[:t],device=device) for v in inputs)
                with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                    net,_=train(Path(tmp),SceneAttention,42,td,device,str(t),False)
                    movement,_=train(Path(tmp),MovementAttention,42,td,device,str(t),False)
                prefix=refs[refs[:,0]<=t]
                ids,y=prefix[:,6],prefix[:,1]
                count=np.bincount(ids,minlength=len(tiles))
                exact=(1+np.bincount(ids,weights=y,minlength=len(tiles)))/(2+count)
                inv=invariant(ids,y,groups)
                labels=torch.as_tensor(y,device=device,dtype=torch.float32)
                visual=weighted(tex,labels)
            for target,m in worlds.items():
                grid=m['tile']
                unknown=np.ones(len(grid),bool)
                if source==target:
                    unknown[m['area']==m['source']]=np.asarray(training[source]['first'][1])>t
                if t:
                    k,lookup,valid=ctx[target]
                    context=np.where(valid,weighted(k,labels),.5)[lookup]
                    probs=[exact[grid],inv[grid],visual[grid],context,neural(net,m,moves,rgb,device)]
                    new,means,masked_means=movement_knn(movement,net,queries[target],m,moves,rgb,distances,
                                            columns,inputs[1][prefix[:,0]-1],labels)
                    probs.extend(new)
                    payload['movement_weights'][source+'_'+target].append(masked_means)
                    payload['scene_weights'][source+'_'+target].append(means)
                else:
                    probs=[np.full(len(grid),.5)]*len(METHODS)
                records=[]
                for method,p in zip(METHODS,probs):
                    z=overlay(p)
                    z[grid<0]=0
                    stats=score(z,m['truth'],unknown)
                    records.append([*stats,pack(z)])
                    rows.append([source,target,t,method,len(grid),int((~unknown).sum()),*stats,stats[0]/len(grid)])
                payload['runs'][source+'_'+target].append(records)
        del ctx,k
    (DEST/'generalization.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
    with (DEST/'generalization.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('source target actions model total tested colored accuracy unseen_colored unseen_accuracy false_pass coverage'.split())
        writer.writerows(rows)


if __name__=='__main__':
    run()
