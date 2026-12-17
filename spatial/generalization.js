function genDecode(row,total){
 const raw=atob(row[5]),size=Math.ceil(total/8)
 if(raw.length!==2*size)throw Error('Unexpected overlay size')
 return Uint8Array.from({length:total},(_,i)=>{
  const b=128>>(i%8),j=i>>3
  return raw.charCodeAt(j)&b?1:raw.charCodeAt(j+size)&b?2:0
 })
}
function genLayout(regions,zones){
 let x=0,y=0,line=0,index=0
 const boxes=regions.map((r,i)=>{
  const w=r.w,h=r.grid.length/w,start=index
  index+=r.grid.length
  if(zones)return {x:zones[i].x/16,y:zones[i].y/16,w,h,start,i}
  return {x:0,y:0,w,h,start,i}
 })
 if(!zones)for(const b of [...boxes].sort((a,b)=>b.h-a.h)){
  if(x+b.w>570){x=0;y+=line+3;line=0}
  b.x=x;b.y=y;x+=b.w+3;line=Math.max(line,b.h)
 }
 return {boxes,total:index,w:Math.max(...boxes.map(b=>b.x+b.w)),h:Math.max(...boxes.map(b=>b.y+b.h))}
}
let redrawGeneral=()=>{}
function openGeneral(){
 const el=$('general'),g=DATA.general
 if(!g){el.textContent='请运行 python -m spatial.generalization 后重建页面';return}
 const methods=g.methods.map(key=>({exact:'完全匹配',invariant:'去方向纹理',texture:'视觉相似',context:'旧对照 · 目标格 3×3',attention:'注意力直接预测',uniform_context:'智能体 · 周围 24 格等权',learned_context:'智能体 · 屏蔽脚下的注意力',scene_context:'智能体 · 5×5 注意力检索'})[key])
 const keys=['poke','firered'],fmt=v=>v==null?'—':pct(v),last=g.steps.length-1
 el.innerHTML=`<section class="pad">
 <div class="row"><h2>随机探索 · 全图预测与双向迁移</h2>
 <label>目标地图 <select id="genTarget"><option value="poke">红版</option><option value="firered">火红版</option></select></label>
 <select id="genModel" aria-label="预测方法"></select>
 <select id="genLayer" aria-label="图层"><option value="prediction">预测上色</option><option value="error">仅看误判</option><option value="tested">实测进度</option><option value="base">原图</option></select></div>
 <p id="genIntro"></p><p id="genExplain"></p>
 <div class="row"><button id="genPlay">▶ 回放</button><button id="genPrev">上个阶段</button><input id="genSeek" type="range" min="0" max="${last}" value="${last}" aria-label="经验采集动作数"><button id="genNext">下个阶段</button><strong id="genTime"></strong></div>
 <div class="row"><div id="genLegend" class="genKeys"></div><select id="genArea" aria-label="查看布局"></select></div>
 <div class="duo">${[0,1].map(j=>'<article><h2 id="gh'+j+'"></h2><div class="genStat" id="gs'+j+'"></div><div id="gw'+j+'"></div><canvas class="genMap"  id="gm'+j+'"></canvas><p id="gl'+j+'"></p></article>').join('')}</div>
 <div class="row"><h2>随采集动作数变化</h2><span style="color:#b5f46b">━ 同版</span><span style="color:#ffae63">━ 跨版零样本</span></div>
 <div class="duo"><article><h2>全图预测覆盖率</h2><canvas class="genChart" id="gc0"></canvas></article><article><h2>未实测上色格准确率</h2><canvas class="genChart" id="gc1"></canvas></article></div>
 <h2>两个目标版本 · 各方法对比</h2><div id="genTable" class="scroll"></div>
 <p>覆盖率 = 高确信度上色格数 ÷ 目标版全部格子。上色准确率只在已上色格中计算。未实测指该次训练未尝试进入的格子，包含不可达区域。跨版不读取目标版经验，实测数为 0。无上色样本时准确率显示为 —。</p>
 <p>随机动作沿用尼比市采集记录，每 30 次重新出生。时间轴包括碰撞。每个阶段只使用截至当时的经验。分数没有独立校准，方法间相同阈值不代表相同可靠性。点击地图可放大单区，再次点击返回全图。</p></section>`
 options('genModel',methods.map((m,i)=>[i,m]));$('genModel').value=String(g.methods.indexOf('scene_context'))
 let target,regions,layout,sources,base,area
 const get=(s,d,j,k)=>g.runs[s+'_'+d][j][k]
 const total=d=>DATA.world[d].regions.reduce((s,r)=>s+r.grid.length,0)
 const tested=(s,d,j)=>s===d?DATA.training[d].frames[g.steps[j]][6]:0
 const columns=['来源 → 目标','方法','实测格','实测进度','上色格','预测覆盖率','上色准确率','未实测上色格','未实测准确率','障碍判为通路']
 function lines(j){
  return keys.flatMap(d=>methods.flatMap((m,k)=>[d,keys.find(x=>x!==d)].map(s=>{
   const v=get(s,d,j,k),n=total(d),count=tested(s,d,j)
   return [editions[s]+' → '+editions[d],m,count,pct(count/n),v[0],pct(v[0]/n),fmt(v[1]),v[2],fmt(v[3]),v[4]]
  })))
 }
 exportRows=[['采集动作数',...columns],...g.steps.flatMap((t,j)=>lines(j).map(r=>[t,...r]))]
 function pause(){clearInterval(timer);timer=null;$('genPlay').textContent='▶ 回放'}
 function seek(j){pause();$('genSeek').value=Math.max(0,Math.min(last,j));draw()}
 function focus(){
  const i=+$('genArea').value
  area=i<0?{x:0,y:0,w:layout.w,h:layout.h,boxes:layout.boxes}:{...layout.boxes[i],boxes:[layout.boxes[i]]}
  const scale=i<0?4:16
  base=document.createElement('canvas')
  base.width=Math.ceil(area.w*scale);base.height=Math.ceil(area.h*scale)
  const c=base.getContext('2d')
  for(const b of area.boxes){
   const ids=regions[b.i].grid.map(v=>v<0?-1:g.maps[target].atlas[v])
   tiles(c,ids,b.w,scale,(b.x-area.x)*scale,(b.y-area.y)*scale)
  }
  draw()
 }
 function setup(){
  target=$('genTarget').value
  sources=[target,keys.find(s=>s!==target)]
  regions=DATA.world[target].regions
  layout=genLayout(regions,target==='poke'?g.zones:null)
  options('genArea',[[-1,'全部布局'],...regions.map((r,i)=>[i,r.name])])
  $('genArea').value='-1'
  $('genIntro').textContent='同一目标图，左侧用同版尼比市训练，右侧仅用另一版尼比市训练。'+(target==='poke'?'红版 29 个标定区按原地图位置显示。':'火红版 309 个独立布局紧凑排列，位置不代表地理连接。')+' 共 '+layout.total.toLocaleString()+' 格。'
  focus()
 }
 function graph(i,j,k){
  const id='gc'+i,[c,w,h]=canvas(id)
  const X=t=>38+t/g.steps[last]*(w-72),Y=v=>10+(1-v)*(h-36)
  c.font='11px Consolas';c.fillStyle='#a7b9ce'
  for(const v of [0,.25,.5,.75,1]){
   c.fillText(100*v+'%',4,Y(v)+4);c.strokeStyle='#29384b';c.beginPath();c.moveTo(38,Y(v));c.lineTo(w-34,Y(v));c.stroke()
  }
  for(const t of [0,500,1000,1500,2000])c.fillText(t,X(t)-6,h-7)
  c.strokeStyle='#8190a2';c.beginPath();c.moveTo(X(g.steps[j]),8);c.lineTo(X(g.steps[j]),h-25);c.stroke()
  sources.forEach((s,p)=>{
   c.fillStyle=c.strokeStyle=p?'#ffae63':'#b5f46b';c.lineWidth=2
   let prev=null
   g.steps.forEach((t,n)=>{
    const r=get(s,target,n,k),v=i?r[3]:r[0]/layout.total
    if(v==null){prev=null;return}
    const x=X(t),y=Y(v)
    if(prev){c.beginPath();c.moveTo(...prev);c.lineTo(x,y);c.stroke()}
    c.beginPath();c.arc(x,y,n===j?4:2,0,Math.PI*2);c.fill();prev=[x,y]
   })
  })
  $(id).onclick=e=>seek(g.steps.reduce((a,t,b)=>Math.abs(X(t)-e.offsetX)<Math.abs(X(g.steps[a])-e.offsetX)?b:a,0))
 }
 function draw(){
  const j=+$('genSeek').value,t=g.steps[j],k=+$('genModel').value,layer=$('genLayer').value
  const mode=g.methods[k],weights=mode==='scene_context'?g.scene_weights:mode==='learned_context'?g.movement_weights:null
  $('genExplain').textContent=weights?'按当前视野和动作学习权重，只比较相同动作执行前的 5×5 视野。白框标出智能体位置。下图为全图去重视野的平均权重（%），实际检索逐视野计算。':mode==='uniform_context'?'以智能体为中心，脚下以外的 24 格等权，只比较相同动作。':mode==='context'?'历史对照，目标格占 70%，周围八格共占 30%。':''
  $('genTime').textContent=t+' / 2,000 次动作'
  $('genLegend').innerHTML=({prediction:'<b style="color:#5bb1ff">■ 预测可走</b>　<b style="color:#ff7575">■ 预测受阻</b>　确信度严格大于 80% 才上色，其余保留原图',error:'蓝色 · 障碍判为通路　红色 · 通路判为障碍',tested:'绿色 · 已尝试进入（含碰撞），跨版无目标实测',base:'未叠加预测的原图'})[layer]
  sources.forEach((source,p)=>{
   const r=get(source,target,j,k),n=layout.total,count=tested(source,target,j)
   const heat=weights?.[source+'_'+target]?.[j]
   $('gw'+p).innerHTML=heat?'<div style="display:flex;gap:10px;flex-wrap:wrap">'+heat.map((a,i)=>a?'<div>动作 '+'ABCD'[i]+'<div style="display:grid;grid-template-columns:repeat(5,28px);font:10px/23px monospace;text-align:center">'+a.map((v,b)=>'<span style="background:rgba(35,151,114,'+Math.sqrt(v)+');'+(b===12?'outline:1px solid white;':'')+'" title="'+(v*100).toFixed(4)+'%">'+(100*v).toFixed(v>=.1?0:1)+'</span>').join('')+'</div></div>':'').join('')+'</div>':''
   $('gh'+p).textContent=(p?'跨版零样本':'同版基线')+'　'+editions[source]+' → '+editions[target]
   $('gs'+p).innerHTML='<b style="color:'+(p?'#ffae63':'#b5f46b')+'">预测覆盖 '+pct(r[0]/n)+'</b>　上色准确率 '+fmt(r[1])+'<br>实测 '+count+' 格 ('+pct(count/n)+')　上色 '+r[0]+' 格　未实测准确率 '+fmt(r[3])
   const values=genDecode(r,n),el=$('gm'+p),[c,w,h]=canvas(el.id)
   const u=Math.min(w/area.w,h/area.h),left=(w-u*area.w)/2,top=(h-u*area.h)/2
   c.drawImage(base,left,top,u*area.w,u*area.h)
   let colored=0,right=0,size=0,pass=0;const types=new Set()
   const train=g.maps[target].source
   for(const b of area.boxes){
    const region=regions[b.i]
    size+=region.grid.length
    for(let i=0;i<region.grid.length;i++){
     const v=values[b.start+i],ok=(v===1)===(region.truth[i]==='1')
     if(v){colored++;right+=+ok;pass+=+(v===1);types.add(region.grid[i])}
     if(layer==='tested'){
      if(p||b.i!==train||DATA.training[target].first[1][i]>t)continue
      c.fillStyle='#53ed9ee0'
     }else{
      if(!v||layer==='base'||(layer==='error'&&ok))continue
      c.fillStyle=v===1?'#0878ffdb':'#ff3434db'
     }
     const x=left+(b.x-area.x+i%b.w)*u,y=top+(b.y-area.y+Math.floor(i/b.w))*u
     c.fillRect(x,y,u+.05,u+.05)
    }
   }
   $('gl'+p).textContent='当前范围　'+colored+' / '+size+' 格上色　覆盖率 '+pct(colored/size)+'　准确率 '+fmt(colored?right/colored:null)+'　涉及 '+types.size+' 种图块 · 可走 '+pass+' 格 · 受阻 '+(colored-pass)+' 格'
   el.onclick=e=>{
    let i=-1
    if(+$('genArea').value<0){
     const x=(e.offsetX-left)/u,y=(e.offsetY-top)/u
     i=layout.boxes.findIndex(b=>x>=b.x&&x<b.x+b.w&&y>=b.y&&y<b.y+b.h)
    }
    $('genArea').value=i;focus()
   }
  })
  graph(0,j,k);graph(1,j,k)
  $('genTable').innerHTML='<table><tr>'+columns.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+lines(j).map((r,i)=>'<tr'+(r[1]===methods[k]&&keys[Math.floor(i/(2*methods.length))]===target?' style="background:#243748"':'')+'>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
 }
 redrawGeneral=draw
 $('genModel').onchange=$('genLayer').onchange=draw
 $('genTarget').onchange=setup;$('genArea').onchange=focus
 $('genSeek').oninput=()=>seek(+$('genSeek').value)
 $('genPrev').onclick=()=>seek(+$('genSeek').value-1);$('genNext').onclick=()=>seek(+$('genSeek').value+1)
 $('genPlay').onclick=()=>{
  if(timer){pause();return}
  if(+$('genSeek').value===last)seek(0)
  $('genPlay').textContent='Ⅱ 暂停'
  timer=setInterval(()=>{const j=+$('genSeek').value+1;$('genSeek').value=j;draw();if(j>=last)pause()},950)
 }
 $('footer').textContent='训练与迁移按 12 个阶段回放，非等间隔。采集轨迹页显示实际视野与足迹。全图覆盖页保留旧版距离阈值对照。'
 setup()
}
