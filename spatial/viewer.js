;(()=>{
const $=id=>document.getElementById(id), atlas=new Image()
const colors=['#65c6ff','#b5f46b','#ffae63','#9d95ff','#ff829a','#56e3d2']
const names={motion:['同版冻结','持续更新','跨版迁移','跨版＋环境'],paired:['单帧','均匀先验','学习先验']}
const places=['尼比市','2 号道路','常青市','1 号道路']
const editions={poke:'红版',firered:'火红版'}
const labels={blocked:'受阻命中',view:'视野命中',loc:'定位命中',move:'位移命中',delta:'差分命中',mae:'差分 MAE'}
const arrows=['↖','↑','↗','←','·','→','↙','↓','↘']
const eq=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i])
const dot=i=>'<i style="--c:'+colors[i]+'"></i>'
const pct=x=>(x*100).toFixed(2)+'%'
const options=(id,pairs)=>$(id).innerHTML=pairs.map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('')
let tab,sets,run,rows,all,idx=0,keys,series,versions,timer,zoom=1,dx=0,dy=0,follow=false,drag,show=[],truth=true,exportRows=[],points=[]
function name(i){return names[tab][i]}
function values(r,k){
 if(k==='loc')return r.points.map(p=>+eq(p,r.pos))
 if(k==='view')return r.pred.map(v=>+eq(v,r.obs))
 if(k==='move'||k==='blocked')return r.motion.map(m=>+(m===r.actual))
 return k==='delta'?r.hits:r.mae
}
function summary(list){
 const vals=keys.map(k=>Array(versions).fill(0))
 for(const r of list)keys.forEach((k,j)=>values(r,k).forEach((v,i)=>vals[j][i]+=v))
 return vals.map(row=>row.map(v=>v/list.length))
}
function frameAt(list,current,paired,fraction){
 const length=paired?list.filter(r=>r.ep===list[current].ep).length:list.length
 const step=Math.round(Math.max(0,Math.min(1,fraction))*(length-1))
 return paired?current-list[current].t+step:step
}
function partnerAt(list,current){
 const partner=list[current].ep+(list[current].ep%2?1:-1)
 const match=list.findIndex(r=>r.ep===partner&&r.t===list[current].t)
 return match<0?current:match
}
function table(){
 const scope=$('scope').value
 const group=scope==='all'?all:scope==='now'?rows.slice(0,idx+1):rows
 const stats=summary(group)
 const fmt=(v,j)=>keys[j]==='mae'?v.toFixed(2):pct(v)
 exportRows=[['版本','样本数',...keys.map(k=>labels[k])]]
 $('scores').innerHTML='<table><thead><tr><th>版本</th>'+keys.map(k=>'<th>'+labels[k]+'</th>').join('')+'</tr></thead><tbody>'+names[tab].map((_,i)=>{
 exportRows.push([name(i),group.length,...stats.map((s,j)=>fmt(s[i],j))])
 return '<tr><td>'+dot(i)+name(i)+'</td>'+stats.map((s,j)=>'<td class="'+(s[i]===(keys[j]==='mae'?Math.min:Math.max)(...s)?'win':'')+'">'+fmt(s[i],j)+'</td>').join('')+'</tr>'
 }).join('')+'</tbody></table>'
 $('desc').textContent=group.length+' 个样本 · '+(tab==='paired'?'含第 0 步。三种方法使用相同画面，比较位置是否完全命中。':'执行前预测位移与下一视野，观察后判断位置。视野按全部像素完全匹配计分。')
}
function plotData(){
 const k=$('metric').value
 if(tab==='paired'){
 const bins=[]
 for(const r of all)(bins[r.t]??=[]).push(r)
 series=bins.map(g=>summary(g)[0])
 }else{
 const sum=Array(versions).fill(0)
 series=rows.map((r,n)=>values(r,k).map((v,i)=>(sum[i]+=v)/(n+1)))
 }
}
function canvas(id){
 const el=$(id),rect=el.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=window.devicePixelRatio||1
 el.width=Math.round(w*dpr);el.height=Math.round(h*dpr)
 const c=el.getContext('2d');c.scale(dpr,dpr);c.imageSmoothingEnabled=false
 return [c,w,h]
}
function chart(){
 const [c,w,h]=canvas('chart'),last=series.length-1
 const X=n=>38+(w-58)*n/Math.max(1,last),Y=v=>10+(h-35)*(1-v)
 c.font='11px Consolas';c.fillStyle='#a0aec0';c.lineWidth=1
 for(let j=0;j<=4;j++){
 const y=Y(j/4);c.fillText(j*25+'%',1,y+4);c.strokeStyle='#2b3645';c.beginPath();c.moveTo(38,y);c.lineTo(w-15,y);c.stroke()
 const n=Math.round(j*last/4);c.fillText(n+(tab==='paired'?0:1),X(n)-4,h-5)
 }
 const selected=tab==='paired'?rows[idx].t:idx
 c.strokeStyle='#8996aa';c.beginPath();c.moveTo(X(selected),6);c.lineTo(X(selected),h-22);c.stroke()
 for(let i=0;i<versions;i++)if(show[i]){
 c.lineWidth=1.8;c.strokeStyle=c.fillStyle=colors[i];c.beginPath()
 series.forEach((v,n)=>c.lineTo(X(n),Y(v[i])));c.stroke()
 c.beginPath();c.arc(X(selected),Y(series[selected][i]),3.6,0,Math.PI*2);c.fill()
 }
 $('tip').innerHTML=series[selected].map((v,i)=>show[i]?dot(i)+name(i)+' '+pct(v):'').filter(Boolean).join('　')
}
function tiles(c,ids,w,s,x,y){
 ids.forEach((id,i)=>{if(id<0)return
 const a=x+i%w*s,b=y+Math.floor(i/w)*s
 c.drawImage(atlas,id%64*16,Math.floor(id/64)*16,16,16,Math.round(a),Math.round(b),Math.round(a+s)-Math.round(a),Math.round(b+s)-Math.round(b))})
}
function map(){
 if(tab==='archive')return
 const [c,w,h]=canvas('map'),r=rows[idx],s=Math.min((w-28)/run.w,(h-28)/run.h)*zoom
 const center=truth||!r.points?r.pos:r.points[show.findIndex(Boolean)]||r.points[0]
 const x=follow?w/2-(center[1]+.5)*s:(w-run.w*s)/2+dx,y=follow?h/2-(center[0]+.5)*s:(h-run.h*s)/2+dy
 tiles(c,r.board||run.map,run.w,s,x,y)
 const xy=p=>[x+(p[1]+.5)*s,y+(p[0]+.5)*s]
 if(truth){
 c.lineWidth=3;c.strokeStyle='#fd566e';c.beginPath()
 for(let n=idx;n>=0&&rows[n].ep===r.ep;n--)c.lineTo(...xy(rows[n].pos))
 c.stroke()
 }
 if(truth){
 const [u,v]=xy(r.pos)
 c.strokeStyle='#101722';c.lineWidth=3;c.strokeRect(u-s*2.5,v-s*2.5,5*s,5*s)
 c.strokeStyle='white';c.lineWidth=1.5;c.setLineDash([5,4]);c.strokeRect(u-s*2.5,v-s*2.5,5*s,5*s);c.setLineDash([])
 c.fillStyle='#ff4768';c.beginPath();c.arc(u,v,Math.min(8,Math.max(4,s*.23)),0,7);c.fill();c.stroke()
 }
 if(r.points)r.points.forEach((p,i)=>{
 if(!show[i])return
 const [u,v]=xy(p),radius=Math.max(8,s*.39)+i*4
 c.beginPath();c.arc(u,v,radius,0,Math.PI*2)
 c.strokeStyle='#101621';c.lineWidth=5;c.stroke();c.strokeStyle=colors[i];c.lineWidth=3;c.stroke()
 })
}
function frames(){
 const r=rows[idx],paired=tab==='paired'
 $('action').textContent='动作 '+r.a
 const arr=[]
 if(paired){
 arr.push(['当前视野',r.obs,''])
 r.points.forEach((p,i)=>{
 const ids=[]
 for(let y=p[0]-2;y<=p[0]+2;y++)for(let x=p[1]-2;x<=p[1]+2;x++)ids.push(y<0||x<0||x>=run.w||y>=run.h?-1:run.map[y*run.w+x])
 arr.push([name(i),ids,'['+p.join(',')+'] '+(eq(p,r.pos)?'✓':'×'),i])
 })
 }else{
 arr.push(['动作前',r.pre,''],['实际结果',r.obs,''])
 const hits=values(r,'view')
 r.pred.forEach((v,i)=>arr.push([names[tab][i],v,(arrows[r.motion[i]]+'  ')+(hits[i]?'命中':'未命中'),i]))
 }
 $('frames').style.setProperty('--n',arr.length)
 $('frames').replaceChildren()
 for(const [label,ids,caption,i] of arr){
 const el=document.createElement('div');el.className='frame'
 el.style.setProperty('--c',colors[i]||'#46546a')
 el.innerHTML=label+'<canvas width="160" height="160"></canvas>'+caption
 const c=el.querySelector('canvas').getContext('2d');c.imageSmoothingEnabled=false
 c.fillStyle='black';c.fillRect(0,0,160,160)
 tiles(c,ids,5,32,0,0);$('frames').append(el)
 }
 $('note').textContent=paired?'显示各方法的地图匹配区域和 [行,列]。不同位置可能有完全相同的画面。':'实际位移 '+arrows[r.actual]+'　·　箭头为预测位移，圆点表示静止。跨版经验来自 '+($('domain').value==='poke'?'火红版':'红版')+'。'
}
function render(){
 const r=rows[idx]
 $('seek').value=idx;$('episode').value=r.ep
 $('where').textContent=('第 '+r.ep+' 回合')+'　/　第 '+r.t+' 步'
 $('count').textContent=(idx+1)+' / '+rows.length
 $('prev').disabled=idx===0;$('next').disabled=idx===rows.length-1
 $('status').textContent=timer?'同步播放中':'空格播放 · ← → 单步'
 frames();map();chart();if($('scope').value==='now')table()
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶ 播放'}
function seek(n){stop();idx=Math.max(0,Math.min(n,rows.length-1));render()}
function play(){
 if(timer){seek(idx);return}
 if(idx===rows.length-1)idx=0
 $('play').textContent='Ⅱ 暂停'
 timer=setInterval(()=>{idx=Math.min(idx+1,rows.length-1);if(idx===rows.length-1)stop();render()},1000/+$('speed').value);render()
}
function region(){
 stop();run=sets[$('region').value];rows=run.rows;all=Object.values(sets).flatMap(s=>s.rows)
 idx=0;zoom=1;dx=dy=0;drag=null;setFollow(false)
 options('episode',[...new Set(rows.map(r=>r.ep))].map(n=>[n,tab==='paired'?'第 '+Math.ceil(n/2)+' 对 · '+(n%2?'A':'B'):'回合 '+n]))
 $('seek').max=rows.length-1
 points=rows.flatMap((r,i)=>{
 const v=r.points||r.pred
 return v.some(x=>!eq(x,v[0]))||(r.pred&&r.pred.some(x=>!eq(x,r.pred[0])))||(r.motion&&new Set(r.motion).size>1)?[i]:[]
 })
 $('diff').disabled=!points.length;plotData();table();render()
}
function init(t){
 stop();tab=t
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab))
 $('lab').hidden=!['motion','paired'].includes(tab);$('archive').hidden=tab!=='archive'
 $('embed').hidden=tab!=='embed'
 $('compare').hidden=tab!=='compare'
 $('long').hidden=!['long','feedback'].includes(tab)
 $('effects').hidden=tab!=='effects'
 $('seeds').hidden=tab!=='seeds'
 $('world').hidden=tab!=='world'
 $('attention').hidden=tab!=='attention'
 $('navigation').hidden=tab!=='navigation'
 $('training').hidden=tab!=='training'
 $('general').hidden=tab!=='general'
 $('probes').hidden=tab!=='probes'
 if(tab==='probes'){openProbes();return}
 if(tab==='general'){openGeneral();return}
 if(tab==='training'){openTraining();return}
 if(tab==='navigation'){openNavigation();return}
 if(tab==='attention'){openAttention();return}
 if(tab==='world'){openWorld();return}
 if(tab==='seeds'){openSeeds();return}
 if(tab==='effects'){openEffects();return}
 if(tab==='long'||tab==='feedback'){openLong();return}
 if(tab==='embed'){openEmbedding();return}
 if(tab==='compare'){compare();return}
 if(tab==='archive'){archive();return}
 const paired=t==='paired'
 sets=DATA.sets[$('domain').value+(paired?'_paired':'')]
 versions=names[t].length;show=Array(versions).fill(true)
 keys=paired?['loc']:['view','move','loc']
 $('metric').hidden=t!=='motion'
 $('pair').hidden=!paired
 $('frameTitle').textContent=paired?'局部视觉与定位':'5 × 5 视野预测'
 $('trendTitle').textContent=paired?'全部配对 · 各步定位准确率':'当前地图 · 累计准确率'
 $('footer').textContent=paired?'相同的初始视野与动作序列，两个不同出生点。曲线按各回合第 N 步汇总，点击曲线跳至本回合对应步骤。':'回放已保存的实验记录。底图为初始地图，圆环是各模型观察后的最可能位置，重合时同心显示。可滚轮缩放、拖动平移。'
 options('region',Object.keys(sets).map(i=>[i,places[i]]))
 if(sets[2])$('region').value=2
 options('metric',keys.filter(k=>k!=='mae').map(k=>[k,labels[k]]))
 $('legend').innerHTML=names[t].map((n,i)=>'<label><input type="checkbox" checked data-id="'+i+'">'+dot(i)+name(i)+'</label>').join('')+('<label class="right"><input type="checkbox" id="truePos" '+(truth?'checked':'')+'><i style="--c:#ff4768"></i>真实轨迹</label>')
 $('legend').onchange=e=>{if(e.target.id==='truePos')truth=e.target.checked;else show[+e.target.dataset.id]=e.target.checked;map();chart()}
 region()
}
// Passability is binary. A direction error while moving is scored separately.
function cellStats(m,model){
 const cells=new Map(),outside=[]
 m.rows.forEach((r,index)=>{
  const [y,x]=r.target
  const miss=(r.actual===4)!==(r.motion[model]===4)
  if(y<0||x<0||y>=m.h||x>=m.w){if(miss)outside.push(index);return}
  const id=y*m.w+x
  if(!cells.has(id))cells.set(id,{id,y,x,tile:m.map[id],tries:0,errors:[],kind:r.actual===4?1:0})
  const cell=cells.get(id)
  cell.tries++
  if(miss)cell.errors.push(index)
 })
 const errors=[...cells.values()].filter(c=>c.errors.length).sort((a,b)=>b.errors.length-a.errors.length)
 return {cells,errors,outside}
}
const ink=['#ff354d','#00bdff'],kindText=['能走却判为不能走','不能走却判为能走']
const selected={}
function paintErrors(d,j,m){
 const model=+$('errorModel').value,enabled=[$('falseBlock').checked,$('falsePass').checked]
 const {cells,errors,outside}=cellStats(m,model)
 const visible=errors.filter(c=>enabled[c.kind])
 const surface=$('map'+j),holder=surface.parentNode
 const size=Math.max(5,Math.min((holder.clientWidth-8)/m.w,505/m.h))*+$('mapZoom').value
 surface.style.width=Math.ceil(size*m.w+8)+'px'
 surface.style.height=Math.ceil(size*m.h+8)+'px'
 const [ctx,w,h]=canvas('map'+j),ox=(w-size*m.w)/2,oy=(h-size*m.h)/2
 const count=kind=>{
  const bad=errors.filter(v=>v.kind===kind)
  return bad.length+' 格 / '+bad.reduce((n,c)=>n+c.errors.length,0)+' 次'
 }
 $('counts'+j).innerHTML='<span style="color:#ff7885">× '+count(0)+'</span><span style="color:#57ceff">○ '+count(1)+'</span><span class="hint">另有 '+outside.length+' 次越界误判</span>'
 const key=[d,$('place').value,model].join('-')
 function highlight(id){
  tiles(ctx,m.map,m.w,size,ox,oy)
  for(const c of visible){
   const x=ox+c.x*size,y=oy+c.y*size,s=size
   ctx.fillStyle=ink[c.kind]+'99';ctx.fillRect(x,y,s,s)
   ctx.beginPath()
   if(c.kind===0){
    ctx.moveTo(x+s*.2,y+s*.2);ctx.lineTo(x+s*.8,y+s*.8)
    ctx.moveTo(x+s*.8,y+s*.2);ctx.lineTo(x+s*.2,y+s*.8)
   }else ctx.arc(x+s/2,y+s/2,s*.32,0,Math.PI*2)
   ctx.strokeStyle='#110d21';ctx.lineWidth=Math.max(2.6,s*.23);ctx.stroke()
   ctx.strokeStyle=ink[c.kind];ctx.lineWidth=Math.max(1.3,s*.13);ctx.stroke()
  }
  if(id!=null){
   const x=ox+id%m.w*size,y=oy+Math.floor(id/m.w)*size
   ctx.strokeStyle='#10131b';ctx.lineWidth=4;ctx.strokeRect(x-1,y-1,size+2,size+2)
   ctx.strokeStyle='white';ctx.lineWidth=2;ctx.strokeRect(x-1,y-1,size+2,size+2)
  }
 }
 const strip=$('textures'+j)
 const textures=new Map()
 for(const c of visible){
  const token=c.kind+'-'+c.tile
  if(!textures.has(token))textures.set(token,{list:[],total:0})
  const item=textures.get(token)
  item.list.push(c);item.total+=c.errors.length
 }
 function inspect(id,n=0,scroll=false){
  selected[key]=id
  highlight(id)
  const cell=cells.get(id),tile=m.map[id],info=$('inspect'+j)
  const y=Math.floor(id/m.w),x=id%m.w
  const misses=cell?.errors.length||0
  const record=misses?m.rows[cell.errors[n]]:null
  let text=cell?'实测 '+cell.tries+' 次 · 误判 '+misses+' 次':'未尝试进入此格'
  if(record)text+=' · '+kindText[cell.kind]
  info.innerHTML='<canvas width="80" height="80"></canvas><div><strong>图块 #'+tile+'　['+y+', '+x+']</strong><p>'+text+'</p>'+
   (record?'<p>回合 '+record.ep+' · 第 '+record.t+' 步 · 动作 '+record.a+' · '+names.motion[model]+'</p><button data-watch>回放此步 ↗</button>'+(misses>1?'<button data-cycle>下次误判 '+(n+1)+'/'+misses+'</button>':''):'')+'</div>'
  const zoomed=info.querySelector('canvas').getContext('2d');zoomed.imageSmoothingEnabled=false
  tiles(zoomed,[tile],1,80,0,0)
  const similar=document.createElement('button')
  similar.textContent='找相似图块'
  similar.onclick=()=>{focusTile=tile;init('embed')}
  info.lastChild.append(similar)
  if(record){
   info.querySelector('[data-watch]').onclick=()=>openReplay(d,cell.errors[n])
   if(misses>1)info.querySelector('[data-cycle]').onclick=()=>inspect(id,(n+1)%misses)
  }
  for(const b of strip.children)b.setAttribute('aria-pressed',String(b.dataset.key===cell?.kind+'-'+tile))
  if(scroll){
   holder.scrollLeft=ox+(x+.5)*size-holder.clientWidth/2
   holder.scrollTop=oy+(y+.5)*size-holder.clientHeight/2
  }
 }
 for(const {list,total} of [...textures.values()].sort((a,b)=>b.total-a.total)){
  const c=list[0],b=document.createElement('button')
  b.dataset.key=c.kind+'-'+c.tile;b.style.setProperty('--c',ink[c.kind])
  b.title=kindText[c.kind]+' · '+list.length+' 格，共 '+total+' 次。重复点击切换同纹理位置'
  b.innerHTML='<canvas width="16" height="16"></canvas>#'+c.tile+' · '+total+'次'
  tiles(b.firstChild.getContext('2d'),[c.tile],1,16,0,0)
  b.onclick=()=>inspect(list[(list.findIndex(v=>v.id===selected[key])+1)%list.length].id,0,true)
  strip.append(b)
 }
 if(!visible.length)strip.textContent='当前筛选没有地图内误判'
 function cellAt(e){
  const x=Math.floor((e.offsetX-ox)/size),y=Math.floor((e.offsetY-oy)/size)
  return x<0||x>=m.w||y<0||y>=m.h?null:y*m.w+x
 }
 surface.onclick=e=>{const id=cellAt(e);if(id!=null)inspect(id)}
 surface.onmousemove=e=>{
  const id=cellAt(e),c=cells.get(id)
  surface.title=id==null?'':'['+Math.floor(id/m.w)+', '+id%m.w+'] #'+m.map[id]+' · '+(c?c.errors.length+' 次误判 / '+c.tries+' 次尝试':'未尝试')
 }
 const active=visible.find(c=>c.id===selected[key])||visible[0]
 if(active)inspect(active.id,0,true)
 else{highlight(null);$('inspect'+j).textContent='点击地图中的格子查看原始图块和尝试次数'}
}
function openReplay(d,n){
 const loc=$('place').value,k=$('measure').value
 $('domain').value=d;init('motion');$('region').value=loc
 $('metric').value=k==='blocked'?'move':k;$('scope').value='region';region();seek(n)
}
function compare(){
 if($('place')){drawCompare();return}
 $('compare').innerHTML=`<div class="row"><h2>红版 × 火红版　双向迁移</h2>
 <div class="row"><select id="place" aria-label="对照地点"></select>
 <select id="measure" aria-label="对照指标"><option value="move">位移命中率</option><option value="blocked">受阻命中率</option><option value="view">视野命中率</option><option value="loc">定位命中率</option></select></div></div>
 <div class="errorTools"><label>地图标记<select id="errorModel"><option value="3">跨版＋环境</option><option value="2">跨版迁移</option><option value="0">同版冻结</option><option value="1">持续更新</option></select></label>
 <label class="red"><input id="falseBlock" type="checkbox" checked>× 能走却判为不能走</label>
 <label class="blue"><input id="falsePass" type="checkbox" checked>○ 不能走却判为能走</label>
 <select id="mapZoom" aria-label="误判地图缩放"><option value="1">全图</option><option value="2">放大 2 倍</option><option value="4">放大 4 倍</option></select></div>
 <p>标记落在尝试进入的目标格。点击查看原图和回放。白框表示选中，未标记处可能未尝试。越界单列，不计入图块。</p>
 <div class="duo" id="duo"></div><div class="row"><h2>全部测试地点</h2><span class="hint">每版 900 步 · 受阻指标只统计未移动样本</span></div>
 <div id="breakdown" class="scroll"></div>`
 options('place',[1,2,3].map(i=>[i,places[i]]))
 $('place').value=2
 for(const id of ['place','measure','errorModel','falseBlock','falsePass','mapZoom'])$(id).onchange=drawCompare
 $('footer').textContent='跨版＋环境在检索前额外比较周围 5×5 格相对纹理。每个地点 10 个随机起点，每次 30 步。仅动作基线按训练集每个动作最常出现的估计位移预测。受阻命中率仅统计实际未移动的步骤。两个版本共用匿名动作映射和动作序列，起点与地形不同。模拟静态地形碰撞，不包含人物、战斗、剧情和特殊移动规则。'
 drawCompare()
}
function drawCompare(){
 const loc=$('place').value,k=$('measure').value
 const control=k==='move'||k==='blocked'
 const score=(list,d)=>{
  const sample=k==='blocked'?list.filter(r=>r.actual===4):list
  const v=[0,1,2,3].map(i=>sample.reduce((n,r)=>n+values(r,k)[i],0)/sample.length)
  if(control)v.push(sample.filter(r=>DATA.priors[d][r.a]===r.actual).length/sample.length)
  return v
 }
 const delta=v=>((v[3]-v[2])*100).toFixed(2)
 const domains=Object.keys(editions)
 $('duo').innerHTML=domains.map((d,j)=>{
  const m=DATA.sets[d][loc],v=score(m.rows,d)
  return '<article><div class="row"><h2>'+editions[d]+' · '+places[loc]+'</h2><span class="hint">'+m.w+' × '+m.h+' 格</span></div>'+
   '<div class="tileMap"><canvas id="map'+j+'"></canvas></div><div class="errorCount" id="counts'+j+'"></div>'+
   '<div class="inspect" id="inspect'+j+'"></div><p>误判图块 · 按次数排序，重复点击切换同纹理位置</p><div class="texture" id="textures'+j+'"></div>'+
   v.map((s,i)=>'<div style="--c:'+colors[i]+'"><div class="row"><span>'+(i===2?editions[domains[1-j]]+' → '+editions[d]:i===4?'仅动作基线':names.motion[i])+'</span><b>'+pct(s)+'</b></div><div class="bar"><div style="width:'+pct(s)+'"></div></div></div>').join('')+
   '<div class="row"><span class="hint">加环境 − 原迁移　'+delta(v)+' 个百分点</span><button data-open="'+d+'">看逐步回放 →</button></div></article>'
 }).join('')
 exportRows=[['测试版本','地点',labels[k]+' · 同版冻结','持续更新','跨版迁移','跨版＋环境',...(control?['仅动作基线']:[]),'环境增益（百分点）']]
 for(const [j,d] of domains.entries()){
  paintErrors(d,j,DATA.sets[d][loc])
  for(const i of [1,2,3,0]){
   const v=score(i?DATA.sets[d][i].rows:Object.values(DATA.sets[d]).flatMap(r=>r.rows),d)
   exportRows.push([editions[d],i?places[i]:'全部',...v.map(pct),delta(v)])
  }
 }
 $('breakdown').innerHTML='<table>'+exportRows.map((r,i)=>'<tr>'+r.map(v=>i?'<td class="'+(r[1]==='全部'?'win':'')+'">'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</table>'
 document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>openReplay(b.dataset.open,0))
}
function archive(){
 $('archive').innerHTML='<div class="row"><h2>Pokémon Red · 通行性泛化</h2><select id="range"><option>仅未探测</option><option>全图</option></select></div><p>同一移动预算下比较预测范围和正确率。覆盖率以整张地图为分母。终点由各版本的探索进度决定，步数可能不同。</p><div class="scroll" id="oldTable"></div>'
 $('footer').textContent='来源为 poke 项目的 model-comparison.csv 和 rotation-comparison.csv。仅保留已记录的阶段，不插值。'
 function fill(){
 const rows=DATA.old.filter(r=>r[4]===$('range').value)
 const head=['版本','阶段','移动步数','实测格数','上色格数','覆盖率','上色准确率','误判通行','误判阻挡']
 exportRows=[head,...rows.map(r=>[0,1,2,3,5,6,8,9,10].map(i=>r[i]+([6,8].includes(i)?'%':'')))]
 const order=[...new Set(rows.map(r=>r[1]))]
 exportRows=[head,...exportRows.slice(1).sort((a,b)=>order.indexOf(a[1])-order.indexOf(b[1]))]
 $('oldTable').innerHTML='<table>'+exportRows.map((row,j)=>'<tr>'+row.map((v,k)=>j?'<td>'+v+([5,6].includes(k)?'<div class="bar"><div style="--c:'+colors[k-5]+';width:'+v+'"></div></div>':'')+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</table>'
 }
 $('range').onchange=fill;fill()
}
/*LONGRUN*/
/*WORLD*/
/*ATTENTION*/
/*NAVIGATION*/
/*TRAINING*/
/*PROBES*/
/*GENERAL*/
/*SEEDS*/
/*EMBEDDING*/
/*EFFECTS*/
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>init(b.dataset.tab))
$('region').onchange=region;$('domain').onchange=()=>{const id=$('region').value,n=idx;init(tab);$('region').value=id;region();seek(n)}
$('episode').onchange=()=>seek(rows.findIndex(r=>r.ep===+$('episode').value))
$('pair').onclick=()=>seek(partnerAt(rows,idx))
$('seek').oninput=e=>seek(+e.target.value);$('play').onclick=play
$('prev').onclick=()=>seek(idx-1);$('next').onclick=()=>seek(idx+1);$('reset').onclick=()=>seek(0)
$('diff').onclick=()=>seek(points.find(n=>n>idx)??points[0])
$('speed').onchange=()=>{if(timer){stop();play()}}
$('scope').onchange=table;$('metric').onchange=()=>{plotData();chart()}
$('chart').onclick=e=>{
 seek(frameAt(rows,idx,tab==='paired',(e.offsetX-38)/Math.max(1,$('chart').clientWidth-58)))
}
function scale(f){zoom=Math.min(8,Math.max(.65,zoom*f));map()}
$('plus').onclick=()=>scale(1.25);$('minus').onclick=()=>scale(.8)
function setFollow(state){
 follow=state
 $('follow').textContent=state?'取消跟随':'跟随'
 $('follow').setAttribute('aria-pressed',String(state))
}
$('fit').onclick=()=>{zoom=1;dx=dy=0;setFollow(false);map()}
$('follow').onclick=()=>{setFollow(!follow);if(follow)zoom=Math.max(zoom,2);else{zoom=1;dx=dy=0}map()}
$('map').onwheel=e=>{e.preventDefault();scale(e.deltaY<0?1.15:1/1.15)}
$('map').onpointerdown=e=>{if(follow)return;drag=[e.clientX-dx,e.clientY-dy];$('map').setPointerCapture(e.pointerId)}
$('map').onpointermove=e=>{if(drag){dx=e.clientX-drag[0];dy=e.clientY-drag[1];map()}}
$('map').onlostpointercapture=()=>drag=null
document.onkeydown=e=>{
 if(!['motion','paired'].includes(tab)||e.target.tagName==='SELECT'||e.ctrlKey||e.metaKey||e.altKey)return
 if(e.key===' '&&(e.target.type==='checkbox'||e.target.tagName==='BUTTON'&&e.target.matches(':focus-visible')))return
 if(e.key===' '&&e.repeat)return
 if(['ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();if(e.key===' ')play();else seek(idx+(e.key==='ArrowLeft'?-1:1))}
}
$('download').onclick=()=>{
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+exportRows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}))
 a.download='comparison-'+tab+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
window.onresize=()=>{if(tab==="probes")return;if(tab==='general'){redrawGeneral();return}if(tab==='training'){redrawTraining();return}if(tab==='navigation'){redrawNav();return}if(tab==='attention'||tab==='world')return;if(tab==='seeds')drawSeeds();else if(tab==='long'||tab==='feedback')drawLong();else if(tab==='embed')drawSpace();else if(tab==='compare')drawCompare();else if(rows&&tab!=='archive'&&tab!=='effects'){map();chart()}}
atlas.onload=()=>init(location.hash==='#probes'&&DATA.probes?'probes':DATA.general?'general':DATA.training?'training':DATA.navigation?'navigation':DATA.attention?'attention':DATA.world?'world':DATA.seeds?'seeds':Object.keys(DATA.long).length?'long':'compare')
atlas.src='data:image/png;base64,'+DATA.atlas
})()
