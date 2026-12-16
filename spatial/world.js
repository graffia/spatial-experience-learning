const worldMethods=['完全匹配','视觉相似','视觉＋环境']
function worldCompare(data,source,t,level){
 const memory=data.runs[source][t], [visual,context]=data.similarity[source][t]
 const groups=[[],[],[]]
 let pos=0
 for(const region of data.regions){
  const base=worldScore(region,memory)
  const rows=[base,...[1,2].map(()=>({region,cells:base.cells.slice(),seen:base.seen,right:base.right,total:base.total}))]
  for(const row of rows)Object.assign(row,{added:0,hits:0,shared:0,both:0})
  for(let i=0;i<base.total;i++,pos++){
   const id=region.grid[i]
   if(id<0||base.cells[i])continue
   for(let k=1;k<=2;k++){
    const code=(k===1?visual.charCodeAt(id):context.charCodeAt(data.lookup[pos]))-48
    if(!(code>0&&code<=level*2))continue
    const pass=code%2===0,ok=pass===(region.truth[i]==='1'),row=rows[k]
    row.cells[i]=ok?(pass?1:2):(pass?3:4)
    row.seen++;row.added++;row.right+=+ok;row.hits+=+ok
   }
   if(rows[1].cells[i]&&rows[2].cells[i]){
    for(let k=1;k<=2;k++){rows[k].shared++;rows[k].both+=+(rows[k].cells[i]<=2)}
   }
  }
  rows.forEach((r,k)=>groups[k].push(r))
 }
 return groups
}
function worldNumbers(arr){
 const sum=k=>arr.reduce((a,r)=>a+r[k],0),n=sum('total'),s=sum('seen'),c=sum('right'),added=sum('added')
 const ratio=(a,b)=>b?a/b:null
 return [n,s,s/n,ratio(c,s),added,ratio(sum('hits'),added),ratio(sum('both'),sum('shared')),c/n]
}
function worldScore(region,memory){
 let seen=0,right=0
 const cells=region.grid.map((tile,i)=>{
  const n=memory[tile]
  if(!n)return 0
  seen++
  const pass=n[1]>n[0],actual=region.truth[i]==='1'
  if(pass===actual){right++;return pass?1:2}
  return pass?3:4
 })
 return {region,cells,seen,right,total:cells.length}
}
function openWorld(){
 const el=$('world')
 if(!DATA.world){el.textContent='请先运行 python -m spatial.world_eval';return}
 el.innerHTML=`<section class="pad"><div class="row"><h2>局部学习 → 全图覆盖</h2>
 <select id="wd" aria-label="版本"><option value="firered">火红版</option><option value="poke">红版</option></select>
 <select id="ws" aria-label="学习地点"></select><select id="wt" aria-label="学习步数"></select>
 <label>距离上限 <select id="wlimit"><option value="1">10 · 严格</option><option value="2" selected>20 · 默认</option><option value="3">35 · 宽松</option></select></label></div>
 <p id="wn"></p><div class="scroll" id="wm"></div>
 <p>三种方法保留完全匹配的预测。新增格为完全匹配未覆盖的格子，共同新增格为两种相似度都接受的新增格。最后一列以当前范围全部格子为分母。</p>
 <div class="row"><h2>覆盖地图</h2><select id="wmethod" aria-label="地图方法"><option value="0">完全匹配</option><option value="1">视觉相似</option><option value="2" selected>视觉＋环境</option></select><label><input type="checkbox" id="wadded"> 只标出新增格</label></div>
 <div class="duo"><article><h2>全部布局 · 点选查看</h2><p>每块代表一个独立布局，颜色越亮，覆盖率越高。白框为学习区。布局按数据顺序排列。</p><div id="wgrid"></div></article>
 <article><select id="wr" aria-label="查看区域"></select><p id="wi"></p><canvas id="wc"></canvas><p id="wlegend"></p></article></div>
 <div id="wlist" class="scroll"></div></section>`
 const names={PewterCity:'尼比市',ViridianCity:'常青市',Route1:'1 号道路','Route1 + PalletTown':'1 号道路（仅北段）',Route2:'2 号道路'}
 const label=n=>names[n]||n
 const colors=['#364150','#b5f46b','#54c3bd','#65a1ff','#ff7885']
 $('wlegend').innerHTML=['无经验','正确可走','正确受阻','误判可走','误判受阻'].map((v,i)=>'<span style="color:'+colors[i]+'">■ '+v+'</span>').join('　')
 let data,rows,groups
 function select(i){
  $('wr').value=i
  const r=rows[i],c=$('wc'),w=r.region.w,h=r.total/w
  c.width=w;c.height=h
  const ctx=c.getContext('2d')
  r.cells.forEach((v,j)=>{ctx.fillStyle=$('wadded').checked&&groups[0][i].cells[j]?'#172029':colors[v];ctx.fillRect(j%w,Math.floor(j/w),1,1)})
  $('wi').textContent=r.seen+' / '+r.total+' 格 · 覆盖 '+pct(r.seen/r.total)+' · 误判 '+(r.seen-r.right)+' 格 · 新增 '+r.added+' 格'
  Array.from($('wgrid').children).forEach((b,j)=>b.classList.toggle('selected',j===+i))
 }
 function update(){
  const source=$('ws').value,t=$('wt').value,mem=data.runs[source][t]
  const level=+$('wlimit').value,method=+$('wmethod').value
  groups=worldCompare(data,source,t,level)
  rows=groups[method]
  $('wadded').disabled=method===0
  if(!method)$('wadded').checked=false
  const red=$('wd').value==='poke'
  $('wn').textContent=(red?'红版仅有 29 个标定区，含房间。1 号道路与真新镇共用一个评估区。':'火红版统计 309 个被引用的独立布局，含室内和洞穴。4 格无法解码，计入无经验。')+'　'+Object.keys(mem).length+' 种有效交互图块 · '+(source==='PewterCity'?'随机采集，分回合':'主动探索，基础种子 42')
  const fields=['范围 / 方法','总格数','覆盖格数','覆盖率','覆盖格准确率','新增格数','新增准确率','共同新增准确率','正确格占比']
  const line=(name,arr)=>[name,...worldNumbers(arr).map((v,i)=>v==null?'—':[0,1,4].includes(i)?v:pct(v))]
  const total=['全部布局','排除学习区'].flatMap((scope,j)=>groups.map((g,k)=>line(scope+' · '+worldMethods[k],j?g.filter(r=>r.region.name!==source):g)))
  const detail=rows.map(r=>line(r.region.name,[r]))
  const table=list=>'<table>'+[fields,...list].map((r,i)=>'<tr'+(list===total&&i&&(i-1)%3===method?' style="background:#263729;color:#c8f78f"':'')+'>'+r.map(v=>i?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</table>'
  $('wm').innerHTML=table(total)
  $('wlist').innerHTML=table(detail)
  const all=groups.flatMap((g,k)=>g.map(r=>line(r.region.name+' · '+worldMethods[k],[r])))
  exportRows=[['版本','学习区','步数','距离上限',...fields],...[...total,...all].map(v=>[$('wd').value,source,t,data.limits[level-1],...v])]
  $('wgrid').replaceChildren(...rows.map((r,i)=>{
   const b=document.createElement('button')
   b.title=r.region.name+' · '+pct(r.seen/r.total)
   b.setAttribute('aria-label',b.title)
   b.style.background='hsl(91 64% '+(10+65*Math.sqrt(r.seen/r.total))+'%)'
   if(r.region.name===source)b.style.border='2px solid white'
   b.onclick=()=>select(i)
   return b
  }))
  select(+$('wr').value)
 }
 function steps(){
  const ts=Object.keys(data.runs[$('ws').value])
  options('wt',ts.map(t=>[t,t+' 步']))
  $('wt').value=ts.at(-1)
  update()
 }
 function version(){
  data=DATA.world[$('wd').value]
  options('ws',Object.keys(data.runs).map(n=>[n,label(n)]))
  $('ws').value='ViridianCity'
  options('wr',data.regions.map((r,i)=>[i,r.name==='Route1 + PalletTown'?'1 号道路 + 真新镇':label(r.name)]))
  $('wr').value=data.regions.findIndex(r=>r.name==='Route2')
  steps()
 }
 $('wlimit').onchange=update;$('wmethod').onchange=update;$('wadded').onchange=()=>select(+$('wr').value)
 $('wd').onchange=version;$('ws').onchange=steps;$('wt').onchange=update;$('wr').onchange=()=>select(+$('wr').value)
 $('footer').textContent='冻结单区交互记录。视觉距离为 4×4 RGB 缩略图的平均绝对差。环境距离使用中心 70% 和周围八格 30%，取最近经验，超过上限则放弃预测。按沿动作位移次数是否过半判断通行。准确率只统计匹配格，未匹配格不作预测。各布局按格数加权。'
 version()
}
