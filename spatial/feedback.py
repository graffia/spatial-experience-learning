"""Per-map visual clusters predict distributions of observed relative shifts."""
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from .embeddings import texture
from .longrun import Agent,run


class Feedback(Agent):
    def __init__(self,board,moves):
        super().__init__(board,moves)
        raw=np.unique(board.reshape(len(self.ids),-1),axis=0).reshape(-1,16,16,3)
        with threadpool_limits(limits=1):
            k=max(1,round(len(raw)**.5))
            self.visual=KMeans(k,n_init=10,random_state=42).fit_predict(texture(raw))
        self.counts=np.zeros((len(raw),9))
        self.prior=np.full(len(raw),.5)
        self.strength=np.zeros(len(raw))

    def update(self,p,a,q):
        v=self.near[p,a]
        old=self.memory.get(v)
        super().update(p,a,q)
        if v not in self.memory or self.memory[v]==old:
            return
        # Registration is unique in trial. Each target cell gets one vote.
        i=self.ids[v]
        if old is not None:
            self.counts[i,7 if old else 4]-=1
        dy,dx=self.moves[a]
        y,x=q//self.w-p//self.w,q%self.w-p%self.w
        self.counts[i,(1+y*dy+x*dx)*3+1+x*dy-y*dx]+=1
        mask=self.visual==self.visual[i]
        c=self.counts[mask]
        n=c.sum(1)
        valid=n>0
        # Each observed texture contributes its empirical shift distribution once.
        cluster=(c[valid]/n[valid,None]).mean(0)
        self.prior[mask]=np.where(valid,c[:,7]/np.maximum(n,1),cluster[7])
        self.strength[mask]=np.where(valid,n/(n+1),.5*valid.sum()/(valid.sum()+2))

    def blend(self,v,prob):
        i=self.ids[v]
        return prob+self.strength[i]*(self.prior[i]-prob)

    def priority(self,v,pr):
        return -abs(self.blend(v,pr)-.5)

    def predict(self):
        return self.blend(slice(None),super().predict())


if __name__=='__main__':
    run(Feedback)
