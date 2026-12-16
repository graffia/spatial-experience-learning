"""Render the recorded seed-42 navigation comparison as a data animation."""
import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .navigation import scenario
from .sensors import ROOT

BG='#0b111b'
CARD='#121d2b'
MUTED='#a7b9ce'
TEXT='#f3f6fb'
CORAL='#ff725e'
GOLD='#ffd269'
W,H=1040,744


@lru_cache(None)
def font(size,bold):
    path=os.environ.get('NAV_FONT_BOLD' if bold else 'NAV_FONT',
                        'msyhbd.ttc' if bold else 'msyh.ttc')
    return ImageFont.truetype(path,size)


def txt(draw,x,y,s,size=17,color=TEXT,bold=False,anchor='lm'):
    draw.text((x,y),str(s),font=font(size,bold),fill=color,anchor=anchor)


def dot(draw,p,r,color,outline=None,width=1):
    x,y=p
    draw.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=outline,width=width)


class Track:
    def __init__(self,base,domain,data,x,title,accent):
        self.x,self.color=x,accent
        env,start,goal=scenario(domain,0)
        self.trace=data['runs']['42']['trace']
        self.hits=np.cumsum([s['collision'] for s in self.trace])
        self.rgb=np.pad(env.board.mean((2,3)).astype('uint8'),((2,2),(2,2),(0,0)))
        h,w=env.allowed.shape
        self.w=w
        self.top=goal[0]-5
        self.scale=4
        self.cx=x+144
        self.y=397-(h-self.top)*2
        d=ImageDraw.Draw(base)
        d.rounded_rectangle((x,82,x+492,660),16,CARD,outline='#28384b')
        d.rounded_rectangle((x+20,102,x+26,127),3,accent)
        txt(d,x+38,114,title,23,accent,True)
        txt(d,x+470,115,'最短路径  '+str(data['shortest'])+' 步',15,MUTED,anchor='rm')
        d.rounded_rectangle((x+14,145,x+274,647),10,'#0a121e')
        for row in range(self.top,h):
            for col in range(w):
                if not env.board[row,col].any():
                    continue
                px,py=self.xy((row,col))
                d.rectangle((px-2,py-2,px+1,py+1),fill='#425670' if env.allowed[row,col] else '#1c293a')
        for row in (h//2,3*h//4):
            py=self.xy((row,0))[1]-2
            for i in range(x+25,x+269,8):
                d.line((i,py,i+3,py),fill='#8697ae')
        for label,row in [('2 号道路',self.top+9),('常青市',h//2+6),('1 号道路',3*h//4+6)]:
            txt(d,x+24,self.xy((row,0))[1],label,12,MUTED)
        for p,c in [(start,'#8596ae'),(goal,GOLD)]:
            dot(d,self.xy(p),6,c,BG,2)
        for offset,label in [(298,'动作步数'),(398,'碰撞次数')]:
            txt(d,x+offset,168,label,16,MUTED)
        txt(d,x+298,270,'局部视觉  ·  5 × 5',16,MUTED)
        txt(d,x+298,499,'估计位置   (行, 列)',15,MUTED)
        txt(d,x+298,580,'定位误差',15,MUTED)

    def xy(self,p):
        return self.cx+(p[1]-self.w//2)*4+2,self.y+(p[0]-self.top)*4+2

    def draw(self,img,t):
        d=ImageDraw.Draw(img)
        n=min(t,len(self.trace)-1)
        x=self.x
        row=self.trace[n]
        path=self.trace[:n+1]
        if n:
            d.line([self.xy(s['estimate']) for s in path],self.color,3,joint='curve')
        for s in path:
            if s['collision']:
                dot(d,self.xy(s['target']),2,CORAL)
        if row['collision']:
            dot(d,self.xy(row['target']),7,None,CORAL,2)
        dot(d,self.xy(row['estimate']),7,BG,self.color,3)
        dot(d,self.xy(row['actual']),2,TEXT)
        txt(d,x+298,210,n,33,TEXT,True)
        txt(d,x+398,210,self.hits[n],33,CORAL,True)
        y,c=row['actual']
        for i,line in enumerate(self.rgb[y:y+5,c:c+5]):
            for j,rgb in enumerate(line):
                a,b=x+298+j*35,293+i*35
                d.rounded_rectangle((a,b,a+32,b+32),3,tuple(rgb))
        dot(d,(x+384,379),8,BG,self.color,3)
        dot(d,(x+384,379),2,TEXT)
        txt(d,x+298,533,'(%d, %d)'%tuple(row['estimate']),23,TEXT,True)
        error=sum(abs(a-b) for a,b in zip(row['actual'],row['estimate']))
        txt(d,x+298,616,str(error)+' 格',22,TEXT,True)
        status,color=('到达',GOLD) if n==len(self.trace)-1 else ('碰撞',CORAL) if row['collision'] else ('移动' if n else '起点',self.color)
        d.rounded_rectangle((x+397,598,x+470,636),8,color)
        txt(d,x+433,616,status,17,BG,True,'mm')


def render():
    records=json.loads((ROOT/'results'/'navigation.json').read_text())
    base=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(base)
    txt(d,22,39,'小视野导航对比',28,TEXT,True)
    txt(d,265,42,'1 号道路  →  常青市  →  2 号道路',18,MUTED)
    txt(d,1016,42,'模型种子 42   /   同步回放',16,MUTED,anchor='rm')
    tracks=[Track(base,'poke',records['poke_0'],20,'红版','#69caff'),
            Track(base,'firered',records['firered_0'],528,'火红版','#aff378')]
    last=max(len(t.trace)-1 for t in tracks)
    for x,color,label in [(28,TEXT,'实际位置'),(151,'#aff378','彩色环与线 · 估计轨迹'),(388,CORAL,'碰撞点'),(490,GOLD,'终点')]:
        dot(d,(x,691),4,color)
        txt(d,x+13,691,label,15,MUTED)
    def frame(t):
        img=base.copy()
        for track in tracks:
            track.draw(img,t)
        d=ImageDraw.Draw(img)
        txt(d,1015,691,f'{t} / {last} 步',17,TEXT,True,'rm')
        d.rounded_rectangle((22,716,1017,722),3,'#2d4058')
        if t:
            d.rounded_rectangle((22,716,22+round(t/last*995),722),3,'#a6d6ff')
        return img
    samples=Image.new('RGB',(W,H*6))
    for i,t in enumerate(np.linspace(0,last,6,dtype=int)):
        samples.paste(frame(t),(0,i*H))
    palette=samples.quantize(256)
    frames=(frame(t).quantize(palette=palette,dither=Image.Dither.NONE) for t in range(last+1))
    dest=ROOT/'results'/'navigation.gif'
    next(frames).save(dest,save_all=True,append_images=frames,loop=0,
                      duration=[1000]+[80]*(last-1)+[3500],optimize=False,disposal=1)
    if shutil.which('ffmpeg'):
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            small=Path(tmp)/'compact.gif'
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(dest),'-filter_complex',
                            '[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
                            '-fps_mode','passthrough','-final_delay','350','-loop','0',str(small)],check=True)
            with Image.open(small) as check:
                assert check.n_frames==last+1
            small.replace(dest)
    print(dest.stat().st_size)


if __name__=='__main__':
    render()
