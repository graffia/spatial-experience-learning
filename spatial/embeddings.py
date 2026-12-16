"""Exploratory, transductive RGB analysis. No actions or masks enter fit_space."""
import csv
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits


def texture(rgb):
    """Four directional grey-level comparisons at two pixel spacings."""
    light = rgb.astype(np.float32) @ np.array([.299,.587,.114],np.float32)
    pad = np.pad(light,((0,0),(2,2),(2,2)),mode='edge')
    signals = []
    for scale in (1,2):
        for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
            y,x = 2+scale*dy,2+scale*dx
            diff = pad[:,y:y+16,x:x+16]-light
            for edge in (diff>4,diff< -4):
                signals.append(edge.reshape(-1,8,2,8,2).sum((2,4)))
    return np.stack(signals,-1).reshape(len(rgb),-1).astype(np.float32)


def fit_space(x,seed=42):
    with threadpool_limits(limits=1):
        pca = PCA(32,svd_solver='full')
        z = pca.fit_transform(x)
        choices = []
        for k in (6,8,10,12,16,20,24):
            km = KMeans(n_clusters=k,n_init=12,random_state=seed).fit(z)
            choices.append((silhouette_score(z,km.labels_),km))
        score,best = max(choices,key=lambda item:item[0])
        xy = TSNE(n_components=2,perplexity=18,random_state=seed,
                  init='pca',learning_rate='auto').fit_transform(z)
    return dict(z=z,xy=xy,group=best.labels_,centers=best.cluster_centers_,
                score=float(score),variance=float(pca.explained_variance_ratio_.sum()),
                basis=pca.components_,mean=pca.mean_)


def compare_neighbors(folder,query=180):
    """Static companion to the interactive search."""
    from matplotlib.figure import Figure
    with np.load(folder/'embeddings.npz') as data:
        ids,rgb = data['ids'],data['rgb']
        with (folder/'tiles.csv').open() as f:
            items = list(csv.DictReader(f))
        i = int(np.flatnonzero(ids==query)[0])
        fig = Figure(figsize=(10,4.4),facecolor='#0e161f')
        for row,mode in enumerate(['rgb','texture']):
            z = data[mode+'_z']
            order = np.argsort(np.linalg.norm(z-z[i],axis=1),kind='stable')
            top = [n for n in order if n!=i and 'poke:' in items[n]['areas']][:5]
            y = .92-row*.48
            fig.text(.035,y,('RGB' if not row else 'Texture')+'   /   FireRed query      →      Red nearest tiles',
                     color='#c3ef97',fontsize=13,weight='bold')
            for col,n in enumerate([i]+top):
                ax = fig.add_axes([.035+col*.16,y-.33,.128,.30])
                ax.imshow(rgb[n],interpolation='nearest')
                ax.set_axis_off()
                ax.text(.5,-.08,f'#{ids[n]}',va='top',ha='center',transform=ax.transAxes,
                        fontsize=11,color='white')
        fig.savefig(folder/'neighbors.png',dpi=125)


def describe(sets,atlas,folder):
    # Append training tiles last so existing map and error IDs remain stable.
    tiles = {}
    for d in ('poke','firered'):
        with np.load(folder/d/'experience.npz') as saved:
            training = atlas.encode(saved['initial'])
        for area,m in [(0,dict(map=training)),*sets[d].items()]:
            for i in m['map']:
                item = tiles.setdefault(i,dict(id=i,areas=[],cells=0,walk=0,stop=0,errors=[0,0]))
                tag = f'{d}:{area}'
                if tag not in item['areas']:
                    item['areas'].append(tag)
                item['cells']+=1
    items = [tiles[i] for i in sorted(tiles)]
    rgb = np.stack([atlas.tiles[r['id']] for r in items])
    spaces = {}
    arrays = dict(rgb=rgb,ids=np.array(sorted(tiles)))
    for mode,features in [('rgb',rgb.reshape(len(rgb),-1).astype(np.float32)),
                          ('texture',texture(rgb))]:
        result = fit_space(features)
        arrays.update({mode+'_'+key:value for key,value in result.items()})
        spaces[mode] = {k:result[k].tolist() for k in ('z','xy','group')}
        spaces[mode].update(score=result['score'],variance=result['variance'])
    np.savez_compressed(folder/'embeddings.npz',**arrays)

    # Join only the ordinary test trajectories, once per action (transfer model).
    for d in ('poke','firered'):
        for area,m in sets[d].items():
            for row in m['rows']:
                y,x = row['target']
                if 0<=x<m['w'] and 0<=y<m['h']:
                    r = tiles[m['map'][y*m['w']+x]]
                    stop = row['actual']==4
                    r['stop' if stop else 'walk']+=1
                    if stop != (row['motion'][2]==4):
                        r['errors'][int(stop)]+=1
                        r.setdefault('example',[d,area,y*m['w']+x])
    with (folder/'tiles.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('id areas cells walk stop false_block false_pass rgb_cluster texture_cluster'.split())
        for n,r in enumerate(items):
            writer.writerow([r['id'],' '.join(r['areas']),r['cells'],r['walk'],r['stop'],
                             *r['errors'],*[v['group'][n] for v in spaces.values()]])
    if 180 in tiles:
        compare_neighbors(folder)
    return dict(items=items,spaces=spaces)
