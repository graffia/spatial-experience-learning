"""World evaluation with frozen, exact visual support from one source region."""
import json
import tarfile
import requests
import numpy as np
from .firered import CACHE, REV, fetch, decode
from .sensors import ROOT
from .longrun import OUT, SHIFTS
from .effects import effects
from .transfer import LIMITS,local_windows,prepare,retrieve


def layouts():
    if not (CACHE/'world-ready').exists():
        with requests.get(f'https://codeload.github.com/pret/pokefirered/tar.gz/{REV}',stream=True,timeout=60) as r:
            r.raise_for_status()
            with tarfile.open(fileobj=r.raw,mode='r|gz') as tar:
                for member in tar:
                    path=member.name.partition('/data/')[2]
                    if (member.isfile() and path.startswith(('layouts/','tilesets/','maps/'))
                            and path.endswith(('/map.bin','tiles.png','metatiles.bin','.pal','/map.json'))):
                        dest=(CACHE/path).resolve()
                        if dest.is_relative_to(CACHE) and not dest.exists():
                            dest.parent.mkdir(exist_ok=True,parents=True)
                            dest.write_bytes(tar.extractfile(member).read())
        (CACHE/'world-ready').touch()
    used={json.loads(p.read_text())['layout'] for p in (CACHE/'maps').rglob('map.json')}
    names={p.parent.name.replace('_',''):p.parent.name for p in CACHE.rglob('tiles.png')}
    names['silphco']='silph_co'
    for x in json.loads(fetch('layouts/layouts.json'))['layouts']:
        if x.get('id') in used:
            name=x['blockdata_filepath'].split('/')[-2]
            yield name,decode(name,x['width'],x['height'],names[x['secondary_tileset'][9:].lower()],x['primary_tileset'][9:].lower(),True)



def red():
    import base64,io,re
    from PIL import Image
    folder=ROOT.parent/'poke'
    png=max(re.findall(r'iVBORw0KGgo[A-Za-z0-9+/=]+',(folder/'agent.html').read_text(encoding='utf8')),key=len)
    image=Image.open(io.BytesIO(base64.b64decode(png))).convert('RGB')
    mask=Image.open(folder/'mask.png').convert('RGB')
    for j,z in enumerate(json.loads((folder/'zones.json').read_text())):
        x,y,w,h=[z[k] for k in ('x','y','w','h')]
        box=x,y,x+w*16,y+h*16
        tiles=np.asarray(image.crop(box)).reshape(h,16,w,16,3).transpose(0,2,1,3,4)
        yield ['PewterCity','Route2','ViridianCity','Route1 + PalletTown'][j] if j<4 else f'Zone {j+1}',(tiles,np.asarray(mask.crop(box))[8::16,8::16,0]>127,np.zeros((h,w),bool))


def build(domain):
    ids={}
    def encode(rgb):
        return np.array([ids.setdefault(v.tobytes(),len(ids)) for v in rgb.reshape(-1,16,16,3)]).reshape(rgb.shape[:-3])
    regions=[]
    sources={}
    for name,(tiles,truth,bad) in (red() if domain=='poke' else layouts()):
        grid=encode(tiles)
        grid[bad]=-1
        regions.append(dict(name=name,w=grid.shape[1],grid=grid.ravel().tolist(),truth=''.join(map(str,truth.astype(int).ravel()))))
        if name in ('PewterCity','Route2','ViridianCity','Route1','Route1 + PalletTown'):
            sources[name]=grid
    black=encode(np.zeros((1,16,16,3),np.uint8))[0]
    with np.load(OUT/domain/'experience.npz') as src:
        moves=[]
        for a in range(4):
            mass=src['posterior'][src['action']==a].sum(0)
            mass[4]=0
            moves.append(SHIFTS[mass.argmax()])
    query,lookup,rgb=prepare(regions,ids,black)
    runs={}
    similarity={}
    for name,board in sources.items():
        if name!='PewterCity':
            r={'Route2':1,'ViridianCity':2,'Route1':3,'Route1 + PalletTown':3}[name]
            if domain=='poke' and r==3:
                board=board[:36]
            key=f'{domain}_{r}'
            folder=OUT/'long'
            start=json.loads((folder/'summary.json').read_text())[key]['start']
            with np.load(folder/f'{key}.npz') as f:
                hist=f['active']
            path=np.r_[np.ravel_multi_index(start,board.shape),hist[:,2]]
            views=np.lib.stride_tricks.sliding_window_view(np.pad(board,2,constant_values=black),(5,5)).reshape(-1,5,5)[path]
            before,after,a=views[:-1],views[1:],hist[:,0]
        else:
            with np.load(OUT/domain/'experience.npz') as src:
                before,after,a=encode(src['before']),encode(src['after']),src['action']
        target,index,valid=effects(before,after,moves,a)
        valid &= target!=black
        views=local_windows(before,a,moves)
        np.testing.assert_array_equal(views[:,4],target)
        similarity[name]={}
        runs[name]={}
        for t in sorted({100,1000,len(a)}):
            data={}
            for tile,shift in zip(target[:t][valid[:t]],index[:t][valid[:t]]):
                data.setdefault(int(tile),[0,0])[int(shift==7)]+=1
            runs[name][t]=data
            sel=valid[:t]
            similarity[name][t]=retrieve(query,rgb,views[:t][sel],index[:t][sel])
    return dict(regions=regions,runs=runs,similarity=similarity,lookup=lookup.tolist(),limits=LIMITS)


if __name__=='__main__':
    result={d:build(d) for d in ('poke','firered')}
    (ROOT/'results'/'world.json').write_text(json.dumps(result,separators=(',',':')))
    for d,v in result.items():
        for name,run in v['runs'].items():
            memory=list(run.values())[-1]
            for omit in [False,True]:
                pairs=[(i,int(t)) for r in v['regions'] if not omit or r['name']!=name for i,t in zip(r['grid'],r['truth'])]
                ok=[int(memory[i][1]>memory[i][0])==t for i,t in pairs if i in memory]
                print(d,name,omit,len(pairs),len(ok),round(len(ok)/len(pairs)*100,2),round(np.mean(ok)*100,2))
