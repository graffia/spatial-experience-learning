"""Build a portable offline comparison viewer from recorded experiments."""
import base64
import csv
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .belief import Belief, SHIFTS
from .sensors import _DELTAS
from .embeddings import describe
from .effects import learn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'out'
ASSETS = Path(__file__).parent


class Atlas:
    def __init__(self):
        self.ids = {}
        self.tiles = []

    def encode(self, view):
        s = view.shape[-2]
        indices = []
        for tile in view.reshape(-1,s,s,3):
            key = tile.tobytes()
            if key not in self.ids:
                self.ids[key] = len(self.tiles)
                self.tiles.append(np.broadcast_to(tile,(16,16,3)))
            indices.append(self.ids[key])
        return indices

    def png(self):
        canvas = Image.new('RGB',(1024,16*((len(self.tiles)+63)//64)))
        for i,t in enumerate(self.tiles):
            canvas.paste(Image.fromarray(t),(16*(i%64),16*(i//64)))
        buf = io.BytesIO()
        canvas.save(buf,format='PNG')
        return base64.b64encode(buf.getvalue()).decode()


def point(p):
    return [int(p[0]),int(p[1])]


def peak(b):
    return point(np.unravel_index(b.argmax(),b.shape))


def spatial(folder, region, paired, atlas):
    modes = ['paired'] if paired else ['zero','online','transfer','context']
    def data(mode):
        with np.load(folder/f'{region}_{mode}.npz') as f:
            keys = 'initial episode step action before after eval_after eval_before belief predicted prior'
            return {k:f[k] for k in keys.split()}
    runs = [data(m) for m in modes]
    d = runs[0]
    for other in runs[1:]:
        for key in ('initial','episode','step','action','before','after','eval_after','eval_before'):
            np.testing.assert_array_equal(d[key],other[key])
    board = d['initial']
    if not paired:
        seed = json.loads((folder/'summary.json').read_text())['config']['seed']
        # Decode the simulator key mapping only for post-hoc evaluation.
        offsets = _DELTAS[np.random.default_rng(seed).permutation(4)]
        targets = d['eval_before'] + offsets[d['action']]
        moved = np.any(d['eval_before'] != d['eval_after'], axis=1)
        np.testing.assert_array_equal(targets[moved], d['eval_after'][moved])
    rows = []
    uniform = np.ones(9)/9
    for i,t in enumerate(d['step']):
        before,after = d['before'][i],d['after'][i]
        pos = point(d['eval_after'][i])
        ep = int(d['episode'][i])+1
        if paired:
            if t==1:
                state = Belief(board,before)
                start = peak(state.belief)
                rows.append(dict(ep=ep,t=0,pos=point(d['eval_before'][i]),a='—',
                                 obs=atlas.encode(before),points=[start]*3))
            state.predict(uniform)
            state.update(before,after,uniform)
            pts = [peak(x) for x in (state.single,state.belief,d['belief'][i])]
        else:
            pts = [peak(r['belief'][i]) for r in runs]
        row = dict(ep=ep,t=int(t),pos=pos,a='ABCD'[d['action'][i]],obs=atlas.encode(after),points=pts)
        if not paired:
            row['target'] = point(targets[i])
            row['pre'] = atlas.encode(before)
            row['pred'] = [atlas.encode(r['predicted'][i]) for r in runs]
            row['motion'] = [int(r['prior'][i].argmax()) for r in runs]
            row['actual'] = SHIFTS.index(tuple(d['eval_after'][i]-d['eval_before'][i]))
        rows.append(row)
    return dict(h=board.shape[0],w=board.shape[1],map=atlas.encode(board),rows=rows)


def motion_controls(sets):
    priors = {}
    for domain in ('poke','firered'):
        with np.load(OUT/'versions'/domain/'experience.npz') as data:
            a,y = data['action'],data['posterior']
            priors[domain] = {key:int(y[a==i].mean(0).argmax()) for i,key in enumerate('ABCD')}
    with (OUT/'versions'/'motion_controls.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['target','region','mode','steps','blocked','motion_accuracy','blocked_recall'])
        for domain in priors:
            other = 'poke' if domain=='firered' else 'firered'
            for region in range(4):
                rows = [r for i,m in sets[domain].items() if region in (0,i) for r in m['rows']]
                for j,mode in enumerate(['zero','online','transfer','context','action_only','source_action_only']):
                    actual = np.array([r['actual'] for r in rows])
                    chosen = priors[other if j==5 else domain]
                    pred = np.array([r['motion'][j] if j<4 else chosen[r['a']] for r in rows])
                    blocked = actual==SHIFTS.index((0,0))
                    hit = pred==actual
                    writer.writerow([domain,region,mode,len(rows),int(blocked.sum()),hit.mean(),
                                     hit[blocked].mean() if blocked.any() else ''])
    return priors


def export_misses(sets):
    with (OUT/'versions'/'tile_errors.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['domain','region','mode','episode','step','action','row','col',
                      'tile_id','error','attempts_on_cell','errors_on_cell'])
        for domain in ('poke','firered'):
            for region,m in sets[domain].items():
                cells = {}
                for r in m['rows']:
                    cells.setdefault(tuple(r['target']),[]).append(r)
                for (y,x),attempts in cells.items():
                    inside = 0<=y<m['h'] and 0<=x<m['w']
                    tile = m['map'][y*m['w']+x] if inside else ''
                    for j,mode in enumerate(('zero','online','transfer','context')):
                        misses = [r for r in attempts if (r['actual']==4)!=(r['motion'][j]==4)]
                        for r in misses:
                            error = ('outside' if not inside else
                                     'false_block' if r['actual']!=4 else 'false_pass')
                            out.writerow([domain,region,mode,r['ep'],r['t'],r['a'],y,x,tile,
                                          error,len(attempts),len(misses)])


def texture_chart(sets,atlas):
    from collections import Counter
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, fontManager
    available = {f.name for f in fontManager.ttflist}
    font = FontProperties(family=next(f for f in ('Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans')
                                      if f in available))
    fig = Figure(figsize=(10,5.2),facecolor='#101722')
    for j,(domain,title) in enumerate([('poke','红版'),('firered','火红版')]):
        for kind,(label,color) in enumerate([('能走却判为不能走','#ff7885'),('不能走却判为能走','#57ceff')]):
            counts = Counter()
            for m in sets[domain].values():
                for r in m['rows']:
                    y,x = r['target']
                    if not (0<=y<m['h'] and 0<=x<m['w']):
                        continue
                    if (r['actual']==4)==bool(kind) and (r['motion'][2]==4)!=bool(kind):
                        counts[m['map'][y*m['w']+x]]+=1
            x0,y0 = .035+j*.5,.89-kind*.5
            fig.text(x0,y0,title+'   /   '+label+'   ·   '+str(sum(counts.values()))+' 次',
                     color=color,fontproperties=font,fontsize=14)
            for i,(tile,n) in enumerate(counts.most_common(4)):
                ax=fig.add_axes([x0+i*.114,y0-.259,.098,.22])
                ax.imshow(atlas.tiles[tile],interpolation='nearest')
                ax.set_axis_off()
                ax.text(.5,-.11,f'#{tile} · {n} 次',ha='center',va='top',transform=ax.transAxes,
                        fontproperties=font,color='white',fontsize=11)
    fig.savefig(OUT/'versions'/'transfer_tiles.png',dpi=140)


def long_data(sets,name='long'):
    folder=OUT/'versions'/name
    modes=('active','feedback') if name=='feedback' else ('random','active')
    if not (folder/'summary.json').exists():
        return {}
    data=json.loads((folder/'summary.json').read_text())
    for key,info in data.items():
        domain,area=key.split('_')
        m=sets[domain][int(area)]
        with np.load(folder/f'{key}.npz') as f:
            info['first']=[]
            info['paths']=[]
            info['maps']=[]
            for i,mode in enumerate(modes):
                first=np.full(info['total'],10001)
                history=f[mode]
                for step,cell in enumerate(history[:,1],1):
                    if cell>=0:
                        first[cell]=min(first[cell],step)
                info['first'].append(first.tolist())
                info['paths'].append([info['start'][0]*m['w']+info['start'][1],*history[:,2].tolist()])
                info['maps'].append([base64.b64encode(np.packbits(prob>.5)).decode()
                                     for prob in f['prob'][i]])
    return data


def build():
    atlas = Atlas()
    sets = {}
    for domain in ('poke','firered'):
        folder = OUT/'versions'/domain
        for paired in (False,True):
            key = domain+('_paired' if paired else '')
            sets[key] = {i:spatial(folder,i,paired,atlas) for i in (1,2,3)}
    for i in (1,2,3):
        for suffix in ('','_paired'):
            a,b = (sets[d+suffix][i]['rows'] for d in ('poke','firered'))
            if [(r['ep'],r['t'],r['a']) for r in a] != [(r['ep'],r['t'],r['a']) for r in b]:
                raise ValueError('Unmatched action sequences')
    export_misses(sets)
    texture_chart(sets,atlas)
    old = []
    for src in ['model-comparison.csv','rotation-comparison.csv']:
        with (ROOT.parent/'poke'/src).open(encoding='utf-8-sig') as f:
            rows = list(csv.reader(f))[1:]
            old.extend(r for r in rows if src.startswith('model') or r[0]=='去方向版')
    embedding = describe(sets,atlas,OUT/'versions')
    seed_path=ROOT/'results'/'seeds.json'
    seeds=json.loads(seed_path.read_text()) if seed_path.exists() else None
    world_path=ROOT/'results'/'world.json'
    world=json.loads(world_path.read_text()) if world_path.exists() else None
    attention_path=ROOT/'results'/'attention.json'
    attention=json.loads(attention_path.read_text()) if attention_path.exists() else None
    navigation_path=ROOT/'results'/'navigation.json'
    navigation=json.loads(navigation_path.read_text()) if navigation_path.exists() else None
    training_path=ROOT/'results'/'training_coverage.json'
    training=json.loads(training_path.read_text()) if training_path.exists() else None
    for domain,info in (training or {}).items():
        with np.load(OUT/'versions'/domain/'experience.npz') as saved:
            info['map']=atlas.encode(saved['initial'])
    general_path=ROOT/'results'/'generalization.json'
    general=json.loads(general_path.read_text()) if general_path.exists() else None
    if general:
        from .world_eval import red,layouts
        for d,loader in [('poke',red),('firered',layouts)]:
            mapping={}
            for r,(name,(board,_,bad)) in zip(world[d]['regions'],loader(),strict=True):
                assert name==r['name']
                ids=atlas.encode(board)
                for i,j in zip(r['grid'],ids):
                    if i>=0 and mapping.setdefault(i,j)!=j:
                        raise ValueError('Global texture mismatch')
            general['maps'][d]['atlas']=mapping
        general['zones']=json.loads((ROOT.parent/'poke'/'zones.json').read_text())
    probe_path=ROOT/"results"/"entry"/"probes.json"
    probes=json.loads(probe_path.read_bytes()) if probe_path.exists() else None
    terrain_path=probe_path.with_name("directional.json")
    directional=json.loads(terrain_path.read_bytes()) if terrain_path.exists() else None
    payload = json.dumps(dict(directional=directional,probes=probes,general=general,training=training,navigation=navigation,attention=attention,world=world,seeds=seeds,sets=sets,atlas=atlas.png(),old=old,priors=motion_controls(sets),effects=learn(sets,OUT/'versions'),embedding=embedding,long=long_data(sets),feedback=long_data(sets,'feedback')),
                         ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    html = (ASSETS/'viewer.html').read_text(encoding='utf8')
    script = (ASSETS/'viewer.js').read_text(encoding='utf8')
    script = script.replace('/*EMBEDDING*/',(ASSETS/'embedding.js').read_text(encoding='utf8'))
    script = script.replace('/*LONGRUN*/',(ASSETS/'longrun.js').read_text(encoding='utf8'))
    script = script.replace('/*EFFECTS*/',(ASSETS/'effects.js').read_text(encoding='utf8'))
    script = script.replace('/*SEEDS*/',(ASSETS/'seeds.js').read_text(encoding='utf8'))
    script = script.replace('/*WORLD*/',(ASSETS/'world.js').read_text(encoding='utf8'))
    script = script.replace('/*ATTENTION*/',(ASSETS/'attention.js').read_text(encoding='utf8'))
    script = script.replace('/*NAVIGATION*/',(ASSETS/'navigation.js').read_text(encoding='utf8'))
    script = script.replace('/*TRAINING*/',(ASSETS/'training.js').read_text(encoding='utf8'))
    script = script.replace('/*GENERAL*/',(ASSETS/'generalization.js').read_text(encoding='utf8'))
    script = script.replace('/*PROBES*/',(ASSETS/'entry_probes.js').read_text(encoding='utf8'))
    html = html.replace('/*SCRIPT*/',script)
    (ROOT/'index.html').write_text(html.replace('/*RECORDS*/',payload),encoding='utf8')


if __name__=='__main__':
    build()

