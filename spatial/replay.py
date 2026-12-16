"""Inspect recorded predictions. Ground truth is drawn only in the evaluator."""
import argparse
import csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from .sensors import pixels, ROOT


def picture(tiles, width, height):
    im = Image.fromarray(pixels(tiles))
    factor = min(width/im.width,height/im.height)
    return im.resize((round(im.width*factor),round(im.height*factor)),Image.Resampling.NEAREST)


def overlay(initial,prob,truth,show_truth):
    im = picture(initial,490,500)
    draw = ImageDraw.Draw(im,'RGBA')
    sy,sx = im.height/prob.shape[0],im.width/prob.shape[1]
    def box(r,c):
        return (c*sx,r*sy,(c+1)*sx-1,(r+1)*sy-1)
    for r,c in np.argwhere(prob>=prob.max()*.02):
        draw.rectangle(box(r,c),fill=(0,255,191,int(190*prob[r,c]/prob.max())))
    draw.rectangle(box(*np.unravel_index(prob.argmax(),prob.shape)),outline='#0047ff',width=2)
    if show_truth:
        r,c = truth
        x,y = (c+.5)*sx,(r+.5)*sy
        draw.ellipse((x-4,y-4,x+4,y+4),fill='#ff3958',outline='white')
    return im


class Replay:
    def __init__(self,root,folder):
        self.root,self.folder = root,folder
        root.title('Spatial Experience Learning')
        self.files = sorted(p.relative_to(folder).as_posix() for p in folder.glob('*/*_*.npz')
                            if p.with_suffix('.csv').exists())
        if not self.files:
            raise FileNotFoundError('Run python -m spatial first')
        tools = ttk.Frame(root,padding=8)
        tools.pack(fill='x')
        self.choice = ttk.Combobox(tools,values=self.files,state='readonly',width=30)
        self.choice.pack(side='left')
        self.choice.current(0)
        self.choice.bind('<<ComboboxSelected>>',self.load)
        self.play = tk.BooleanVar(value=True)
        self.truth = tk.BooleanVar(value=False)
        ttk.Checkbutton(tools,text='播放',variable=self.play).pack(side='left',padx=16)
        ttk.Checkbutton(tools,text='显示真实位置（仅评估）',variable=self.truth,
                        command=self.draw).pack(side='left')
        self.canvas = tk.Canvas(root,width=1010,height=625,bg='#0c1926',highlightthickness=0)
        self.canvas.pack()
        self.slider = tk.Scale(root,orient='horizontal',command=lambda _:self.draw())
        self.slider.pack(fill='x')
        root.bind('<space>',lambda _:self.play.set(not self.play.get()))
        root.bind('<Left>',lambda _:self.seek(-1))
        root.bind('<Right>',lambda _:self.seek(1))
        self.load()
        self.tick()

    def load(self,event=None):
        path = self.folder/self.choice.get()
        with np.load(path) as d:
            self.data = {k:d[k] for k in d.files}
        with path.with_suffix('.csv').open() as f:
            self.rows = list(csv.DictReader(f))
        self.slider.configure(to=len(self.rows)-1)
        self.slider.set(0)
        self.draw()

    def seek(self,step):
        self.play.set(False)
        self.slider.set(self.slider.get()+step)

    def tick(self):
        if self.play.get():
            self.slider.set((self.slider.get()+1)%len(self.rows))
        self.root.after(350,self.tick)

    def draw(self):
        i = self.slider.get()
        row,d,c = self.rows[i],self.data,self.canvas
        c.delete('all')
        self.images = []
        def title(x,y,s,color='#ecf3fc',size=12):
            c.create_text(x,y,text=s,anchor='nw',fill=color,font=('Microsoft YaHei UI',size,'bold'))
        def image(x,y,im):
            self.images.append(ImageTk.PhotoImage(im))
            c.create_image(x,y,image=self.images[-1])
        prob = d['belief'][i]
        title(18,14,'初始地图   /   动作后的位置分布',size=15)
        image(263,304,overlay(d['initial'],prob,d['eval_after'][i],self.truth.get()))
        title(18,574,'青色 概率分布     蓝框 最可能位置     红点 真实位置','#66e3c8')
        title(542,14,f"回合 {int(row['episode'])+1}    第 {row['step']} 步    动作 {row['action']}",size=15)
        for k,x,y,name in [('before',644,171,'动作前'),('predicted',868,171,'预测下一视野'),
                           ('after',644,423,'实际下一视野')]:
            title(x-95,y-126,name)
            image(x,y,picture(d[k][i],190,190))
        title(770,300,'动作前预测的位移概率')
        for j,v in enumerate(d['prior'][i]):
            x,y = 774+(j%3)*63,341+(j//3)*54
            c.create_rectangle(x,y,x+59,y+50,fill='#%02x%02x%02x'%(20,48+int(v*110),73+int(v*64)),outline='')
            title(x+6,y+13,f'{v:.0%}',size=10)
        title(542,537,f"定位峰值 {prob.max():.1%}    位置熵 {float(row['entropy']):.2f} bit")
        title(542,574,f"视野 MAE {float(row['view_mae']):.2f}    最近经验 #{row['nearest']}",'#66e3c8')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'out'/'versions')
    root = tk.Tk()
    Replay(root,p.parse_args().out)
    root.mainloop()

