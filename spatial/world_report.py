"""Independent scoring of frozen support and predictions."""
import csv
import json
import numpy as np
from .sensors import ROOT


def evaluate(domain,data):
    regions=data['regions']
    grid=np.concatenate([r['grid'] for r in regions])
    truth=np.frombuffer(''.join(r['truth'] for r in regions).encode(),dtype='u1')==49
    names=np.repeat(np.arange(len(regions)),[len(r['grid']) for r in regions])
    for source,steps in data['runs'].items():
        other=names!=next(j for j,r in enumerate(regions) if r['name']==source)
        for step,memory in steps.items():
            exact=np.zeros(grid.max()+1,dtype=int)
            for k,(a,b) in memory.items():
                exact[int(k)]=1+int(b>a)
            base=np.where(grid>=0,exact[grid],0)
            v,c=[np.frombuffer(s.encode(),dtype='u1')-48 for s in data['similarity'][source][step]]
            visual=np.where(grid>=0,v[grid],0)
            context=c[data['lookup']]
            for j,limit in enumerate(data['limits'],1):
                def extend(x):
                    return np.where(base,base,np.where((x>0)&(x<=2*j),2-x%2,0))
                pred=[base,extend(visual),extend(context)]
                for scope,mask in [('all',np.ones(grid.size,bool)),('other',other)]:
                    shared=mask&(base==0)&(pred[1]>0)&(pred[2]>0)
                    for method,p in zip(('exact','visual','context'),pred):
                        covered=mask&(p>0)
                        new=covered&(base==0)
                        right=(p==2)==truth
                        def acc(m):
                            return right[m].mean() if m.any() else ''
                        yield [domain,source,step,limit,scope,method,mask.sum(),covered.sum(),
                               covered.sum()/mask.sum(),acc(covered),new.sum(),acc(new),acc(shared&(p>0)),
                               (right&covered).sum()/mask.sum()]


if __name__=='__main__':
    folder=ROOT/'results'
    with (folder/'world_comparison.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('domain source step limit scope method total covered coverage accuracy added added_accuracy shared_added_accuracy correct_fraction'.split())
        for domain,data in json.loads((folder/'world.json').read_text()).items():
            writer.writerows(evaluate(domain,data))
