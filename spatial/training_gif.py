"""Training coverage animation. Each frame includes all actions through the shown step."""
import json
from PIL import Image, ImageDraw
from .nav_gif import ROOT, BG, CARD, MUTED, TEXT, txt, robot

COLORS=['#253346','#3888b5','#ff9965','#a6e477']


def render():
    data=json.loads((ROOT/'results'/'training_coverage.json').read_text())
    last=len(data['poke']['frames'])-1
    ticks=list(range(0,last,5))+[last]
    def frame(t):
        image=Image.new('RGB',(1040,686),BG)
        d=ImageDraw.Draw(image)
        txt(d,22,38,'尼比市 · 训练探索覆盖',26,TEXT,True)
        txt(d,1014,38,f"第 {data['poke']['frames'][t][1]} 回合    /    {t:,} 步",20,TEXT,True,'rm')
        for col,(domain,m) in enumerate(data.items()):
            x=20+508*col
            w,h=m['w'],m['h']
            total=w*h
            pos,ep,_,_,collisions,*counts=m['frames'][t]
            d.rounded_rectangle((x,78,x+492,600),16,CARD,outline='#304156')
            txt(d,x+18,109,['红版','火红版'][col],22,TEXT,True)
            txt(d,x+474,109,f'{w} × {h} 格    ·    碰撞 {collisions} 次',16,MUTED,anchor='rm')
            s=min(450//w,390//h)
            left=x+246-w*s//2
            top=333-h*s//2
            for i,(seen,attempt,visited) in enumerate(zip(*m['first'])):
                a,b=left+(i%w)*s,top+(i//w)*s
                color=COLORS[3 if visited<=t else 2 if attempt<=t else 1 if seen<=t else 0]
                d.rectangle((a,b,a+s-2,b+s-2),fill=color)
            cx,cy=left+(pos%w)*s+s//2,top+(pos//w)*s+s//2
            box=(left+(pos%w-2)*s,top+(pos//w-2)*s,left+(pos%w+3)*s-1,top+(pos//w+3)*s-1)
            d.rectangle(box,outline=TEXT,width=2)
            robot(d,cx,cy)
            for j,label in enumerate(['看过','尝试进入','走过']):
                a=x+20+j*158
                txt(d,a,548,f'{label}  {counts[j]} 格',14,MUTED)
                txt(d,a,576,f'{counts[j]/total:.2%}',21,COLORS[j+1],True)
        for j,label in enumerate(['未观察','仅看过','尝试未进入','走过']):
            a=26+j*144
            d.rounded_rectangle((a,619,a+16,635),3,COLORS[j])
            txt(d,a+24,626,label,15,TEXT)
        txt(d,1014,626,'白框  5 × 5 视野    ·    每 30 步随机换起点',15,MUTED,anchor='rm')
        d.rounded_rectangle((22,657,1018,664),3,'#36455a')
        if t:
            d.rounded_rectangle((22,657,22+round(996*t/last),664),3,'#64d6db')
        return image
    palette=frame(last).quantize(256)
    frames=(frame(t).quantize(palette=palette,dither=Image.Dither.NONE) for t in ticks)
    next(frames).save(ROOT/'results'/'training_coverage.gif',save_all=True,append_images=frames,
                      duration=[900]+[60]*(len(ticks)-2)+[3500],disposal=1,loop=0,optimize=False)


if __name__=='__main__':
    render()
