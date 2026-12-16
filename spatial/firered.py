"""Decode static RGB observations and grid collision bits for research."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
from pathlib import Path
import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REV = 'ce6406d8c2eaf46d543c8a2606de0c3cb1951982'
BASE = f'https://raw.githubusercontent.com/pret/pokefirered/{REV}/data/'
CACHE = Path(__file__).resolve().parents[1]/'out'/'fr-input'/REV
REGIONS = [('PewterCity',48,40,'pewter_city'),('Route2',24,80,'viridian_city'),
           ('ViridianCity',48,40,'viridian_city'),('Route1',24,40,'pallet_town')]


def fetch(path):
    target = CACHE/path
    if not target.exists():
        with requests.Session() as session:
            session.mount('https://',HTTPAdapter(max_retries=Retry(
                total=3,backoff_factor=.5,status_forcelist=[429,500,502,503,504])))
            r = session.get(BASE+path,timeout=25)
            r.raise_for_status()
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp = target.with_suffix('.part')
        tmp.write_bytes(r.content)
        tmp.replace(target)
    return target.read_bytes()


@lru_cache(None)
def tilebank(name,primary):
    if name=='silph_co':
        tiles,_,rgb=tilebank('condominiums',False)
        return tiles,np.frombuffer(fetch('tilesets/secondary/silph_co/metatiles.bin'),dtype='<u2').reshape(-1,2,2,2),rgb
    base = 'tilesets/'+('primary/' if primary else 'secondary/')+name+'/'
    palettes = range(7) if primary else range(7,13)
    paths = ['tiles.png','metatiles.bin']+[f'palettes/{i:02}.pal' for i in palettes]
    with ThreadPoolExecutor(5) as pool:
        png,blocks,*colors = pool.map(fetch,[base+p for p in paths])
    idx = np.array(Image.open(io.BytesIO(png)))
    tiles = idx.reshape(-1,8,idx.shape[1]//8,8).transpose(0,2,1,3).reshape(-1,8,8)
    rgb = np.array([[list(map(int,line.split())) for line in pal.decode().splitlines()[3:19]]
                    for pal in colors],dtype=np.uint8)
    return tiles,np.frombuffer(blocks,dtype='<u2').reshape(-1,2,2,2),rgb


@lru_cache(None)
def region(index):
    name,w,h,secondary = REGIONS[index]
    return decode(name,w,h,secondary,'general')


def decode(name,w,h,secondary,base,report=False):
    grid = np.frombuffer(fetch(f'layouts/{name}/map.bin'),dtype='<u2').reshape(h,w)
    primary = tilebank(base,True)
    assert len(primary[0])==len(primary[1])==640
    tiles,blocks,palette = [np.concatenate(parts) for parts in zip(primary,tilebank(secondary,False))]
    ids = grid & 1023
    unique,inv = np.unique(ids,return_inverse=True)
    codes = blocks[unique]
    indices = codes & 1023
    invalid = (indices>=len(tiles)) | ((codes>>12)>=len(palette))
    if not report and invalid.any():
        raise ValueError(name)
    codes = np.where(invalid,0,codes)
    pixels = tiles[codes & 1023]
    pixels = np.where((codes & 1024)[...,None,None],pixels[...,::-1],pixels)
    pixels = np.where((codes & 2048)[...,None,None],pixels[...,::-1,:],pixels)
    rgb = palette[(codes>>12)[...,None,None],pixels]
    merged = np.where((pixels[:,1]!=0)[...,None],rgb[:,1],rgb[:,0])
    full = merged.transpose(0,1,3,2,4,5).reshape(-1,16,16,3)
    result = full[inv.reshape(h,w)],(grid & 0x0c00)==0
    if report:
        return (*result,invalid.any((1,2,3))[inv.reshape(h,w)])
    return result
