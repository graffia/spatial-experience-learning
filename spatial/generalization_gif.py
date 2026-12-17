"""Four synchronized, area-weighted visual-transfer reports."""
import base64
import json
from PIL import Image,ImageDraw
import numpy as np
from .nav_gif import ROOT,txt,BG,TEXT,CARD,MUTED

def layout(regions,zones):
    x=y=line=0
    boxes=[]
    for j,r in enumerate(regions):
        w=r['w']
        h=len(r['grid'])//w
        if zones:
            x,y=(round(zones[j][v]/16) for v in ('x','y'))
        boxes.append((x,y,w,h))
    if zones:
        return boxes
    for j in sorted(range(len(boxes)),key=lambda j:-boxes[j][3]):
        _,_,w,h=boxes[j]
        if x+w>570:
            x=0
            y+=line+3
            line=0
        boxes[j]=(x,y,w,h)
        x+=w+3
        line=max(line,h)
    return boxes


def render():
    folder=ROOT/'results'
    data=json.loads((folder/'generalization.json').read_text())
    worlds=json.loads((folder/'world.json').read_text())
    zones=json.loads((ROOT.parent/'poke'/'zones.json').read_text())
    labels={'poke':'红版','firered':'火红版'}
    method=data['methods'].index('texture')
    boards={}
    for d in labels:
        boxes=layout(worlds[d]['regions'],zones if d=='poke' else None)
        rgb=np.frombuffer(base64.b64decode(data['maps'][d]['colors']),'u1').reshape(-1,3)
        neutral=rgb.mean(1).astype('u1')//4+48
        boards[d]=boxes,np.repeat(neutral[:,None],3,axis=1)

    frames=[]
    for j,t in enumerate(data['steps']):
        im=Image.new('RGB',(1120,900),BG)
        draw=ImageDraw.Draw(im)
        txt(draw,22,37,'尼比市随机探索  /  全图通行性迁移',25,TEXT,True)
        txt(draw,1090,37,f'{t:,} / 2,000 次动作',23,TEXT,True,'rm')
        for col,d in enumerate(labels):
            boxes,base=boards[d]
            n=len(base)
            for row,s in enumerate([d,next(v for v in labels if v!=d)]):
                x=16+552*col
                y=74+376*row
                v=data['runs'][s+'_'+d][j][method]
                bits=np.unpackbits(np.frombuffer(base64.b64decode(v[-1]),'u1').reshape(2,-1),axis=1)[:,:n]
                rgb=base.copy()
                rgb[bits[0]>0]=[28,145,255]
                rgb[bits[1]>0]=[255,72,93]
                grid=Image.new('RGB',(max(a+w for a,b,w,h in boxes),max(b+h for a,b,w,h in boxes)),CARD)
                offset=0
                for a,b,w,h in boxes:
                    grid.paste(Image.fromarray(rgb[offset:offset+w*h].reshape(h,w,3)),(a,b))
                    offset+=w*h
                scale=min(514/grid.width,270/grid.height)
                thumb=grid.resize((round(grid.width*scale),round(grid.height*scale)),Image.Resampling.NEAREST)
                draw.rounded_rectangle((x,y,x+536,y+364),12,CARD)
                im.paste(thumb,(x+268-thumb.width//2,y+48))
                color='#ffb277' if row else '#b5f46b'
                txt(draw,x+18,y+24,('跨版  ' if row else '同版  ')+labels[s]+' → '+labels[d],19,color,True)
                txt(draw,x+516,y+24,f'{v[0]:,} / {n:,} 格',16,MUTED,False,'rm')
                txt(draw,x+18,y+339,f'预测覆盖 {v[0]/n:.2%}',19,TEXT,True)
                acc='—' if v[1] is None else f'{v[1]:.2%}'
                txt(draw,x+516,y+339,'上色准确率 '+acc,18,TEXT,True,'rm')
        txt(draw,22,854,'视觉相似度  ·  确信度 > 80%',18,TEXT)
        txt(draw,410,854,'■ 预测可走',17,'#48acff')
        txt(draw,565,854,'■ 预测受阻',17,'#ff596b')
        txt(draw,730,854,'■ 证据不足',17,MUTED)
        txt(draw,1090,854,'按阶段回放',16,MUTED,False,'rm')
        frames.append(im)
    frames[0].save(folder/'generalization.gif',save_all=True,append_images=frames[1:],duration=[900]*11+[3500],loop=0)
    frames[-1].resize((672,540)).save(ROOT/'out'/'transfer-preview.png')


if __name__=='__main__':
    render()
