"""Compare per-cell incoming movement profiles with independently clustered RGB."""
import csv
import hashlib
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits
from matplotlib.figure import Figure
from .attention import SceneAttention, OUT, DOMAINS
from .learner import features
from .belief import SHIFTS
from .sensors import Simulator, ROOT

DEST=ROOT/'results'/'entry'
NAMES=['PewterCity','Route2','ViridianCity','Route1']


def clusters(x):
    # Select k within each space, without looking at agreement.
    x=x.astype(float)
    candidates=[]
    for k in range(2,11):
        labels=KMeans(k,n_init=10,random_state=42).fit_predict(x)
        score=silhouette_score(x,labels,sample_size=1000,random_state=42)
        candidates.append((score,labels))
    return max(candidates,key=lambda pair:pair[0])[1]


@torch.no_grad()
def incoming(net,moves,board,shifts=SHIFTS):
    h,w=board.shape[:2]
    y,x=np.mgrid[1:h-1,1:w-1].reshape(2,-1)
    windows=np.lib.stride_tricks.sliding_window_view(
        np.pad(board,((2,2),(2,2),(0,0),(0,0),(0,0))),(5,5),axis=(0,1))
    windows=windows.transpose(0,1,5,6,2,3,4)
    inputs=torch.from_numpy(features(windows.reshape(h*w,5,5,16,16,3))).view(h,w,25,48)
    p=[]
    jumps=[]
    for a,(dy,dx) in enumerate(moves):
        z,_=net(inputs[y-dy,x-dx],torch.full((len(x),),a))
        ids=[4,shifts.index((dy,dx))]
        if (2*dy,2*dx) in shifts:
            ids.append(shifts.index((2*dy,2*dx)))
        probs=z[:,ids].softmax(1)
        p.append(probs[:,1:].sum(1).numpy())
        if len(ids)==3:
            jumps.append(probs[:,2].numpy())
    if jumps:
        return np.column_stack((y,x)),board[y,x],np.column_stack(p),np.column_stack(jumps)
    return np.column_stack((y,x)),board[y,x],np.column_stack(p).astype(float)


def collect(domain):
    folder=OUT/domain
    path=folder/'experience.npz'
    ckpt=torch.load(folder/'attention_SceneAttention_42.pt',map_location='cpu',weights_only=True)
    assert ckpt['digest']==hashlib.sha256(path.read_bytes()).hexdigest()
    net=SceneAttention()
    net.load_state_dict(ckpt['weights'])
    with np.load(path) as f:
        moves=[]
        for a in range(4):
            mass=f['posterior'][:50][f['action'][:50]==a].sum(0)
            mass[4]=0
            moves.append(SHIFTS[mass.argmax()])
    assert set(moves)=={(-1,0),(1,0),(0,1),(0,-1)}
    rows=[]
    for r in (1,2,3):
        xy,rgb,p=incoming(net.eval(),moves,Simulator(domain,'test',r).board)
        rows.append((np.column_stack((np.full(len(p),r),xy)),rgb,p))
    return [np.concatenate(c) for c in zip(*rows)]


def run():
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    fig=Figure(figsize=(10,6),layout='constrained')
    axes=fig.subplots(2,2)
    with (DEST/'scores.csv').open('w',newline='') as f,threadpool_limits(limits=1):
        out=csv.writer(f)
        out.writerow(['domain','profile','cells','visual_k','profile_k','ARI','AMI'])
        for row,domain in enumerate(DOMAINS):
            coords,rgb,p=collect(domain)
            visual=clusters(PCA(32,svd_solver='randomized',random_state=42).fit_transform(
                rgb.reshape(len(p),-1).astype(float)))
            avg=p.mean(1,keepdims=True)
            groups=[]
            for name,z in [('ABCD',p),('mean',avg),('direction',p-avg)]:
                labels=clusters(z)
                groups.append(labels)
                record=[domain,name,len(p),int(visual.max()+1),int(labels.max()+1),
                        adjusted_rand_score(visual,labels),adjusted_mutual_info_score(visual,labels)]
                out.writerow(record)
                print(record)
            with (DEST/(domain+'.csv')).open('w',newline='') as cells:
                writer=csv.writer(cells)
                writer.writerow(['map','row','col','A','B','C','D','rgb_cluster','entry_cluster','mean_cluster','direction_cluster'])
                for (r,y,x),v,g in zip(coords,p,np.column_stack([visual,*groups])):
                    writer.writerow([NAMES[r],y,x,*v,*g])
            entry=groups[0]
            counts=np.zeros((visual.max()+1,entry.max()+1))
            np.add.at(counts,(visual,entry),1)
            centers=np.stack([p[entry==k].mean(0) for k in range(counts.shape[1])])
            title=['Red','FireRed'][row]
            for ax,m,head,cols in zip(axes[row],[counts/counts.sum(0),centers.T],
                    ['RGB composition per entry cluster','Mean entry confidence'],[range(len(counts)),'ABCD']):
                ax.imshow(m,vmin=0,vmax=1,cmap='Blues',aspect='auto')
                ax.set_xticks(range(len(centers)),[f'E{i} (n={int(n)})' for i,n in enumerate(counts.sum(0))],fontsize=8)
                ax.set_yticks(range(len(m)),list(cols))
                ax.set_title(title+' | '+head,fontsize=11)
                for (i,j),v in np.ndenumerate(m):
                    ax.text(j,i,f'{v:.1%}',ha='center',va='center',fontsize=8,color='white' if v>.55 else '#153451')
    fig.savefig(DEST/'comparison.png',dpi=140)


if __name__=='__main__':
    run()
