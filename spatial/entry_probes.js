function openProbes(){
 const root=$('probes')
 if(!DATA.probes){root.textContent='请运行 spatial.entry_clusters、spatial.entry_probes 后重建页面';return}
 root.innerHTML=`<style>
 #probes p{margin:9px 0;line-height:1.6}
 #probes .prGrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
 #probes article{background:#111b27;padding:14px;border-radius:10px;min-width:0}
 #probes canvas{image-rendering:pixelated;display:block}
 #prMap{width:auto;height:auto;cursor:crosshair;max-width:100%;max-height:580px;margin:auto}
 #prList{display:grid;grid-template-columns:repeat(auto-fill,minmax(75px,1fr));gap:5px;max-height:245px;overflow:auto}
 #prList canvas{margin:auto auto 5px}
 #prList button{font-size:12px;padding:6px}
 #prList .chosen{border-color:#c0f990;background:#254039}
 #probes .prStats{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}
 #probes .prStats div{flex:auto;padding:12px;background:#1c2836;border-radius:8px}
 #probes strong{color:#bbef92}
 #prDetail{display:flex;flex-wrap:wrap;align-items:center;gap:14px;margin:14px 0}
 #probes td,#probes th{text-align:center;padding:7px}
 @media(max-width:860px){#probes .prGrid{grid-template-columns:minmax(0,1fr)}}
 </style><section class="pad">
 <div class="row"><h2>三种聚类 · 逐格核对</h2><select id="prPhysics" aria-label="地形规则"><option value="hop">方向地形 · 重训</option><option value="static">静态地形 · 旧版</option></select><select id="prGame" aria-label="游戏版本"><option value="firered">火红版</option><option value="poke">红版</option></select>
 <select id="prScope" aria-label="聚类样本"><option value="14">含部分实测</option><option value="5">仅四向测齐</option></select></div>
 <div class="prStats" id="prStats"></div>
 <p id="prSummary"></p><p>上方为本版三张测试地图的聚类一致性。AMI 和 ARI 越接近 1 越一致，0 接近随机。实测只从可站立的相邻格执行动作，缺失保留为 —。四向测齐会排除本批所有跳台。</p>
 <div class="row"><select id="prRegion" aria-label="地图"></select>
 <select id="prFilter" aria-label="不一致类型"><option value="jump">单向跳台</option><option value="miss">漏判跳跃</option><option value="falseJump">误报跳跃</option><option value="reverse">跳台反向误判</option><option value="error">任一实测方向误判</option><option value="pass">预测移动却受阻</option><option value="block">预测受阻却移动</option><option value="v">偏离视觉簇多数实测</option><option value="e">偏离预测簇多数实测</option><option value="both">同时偏离两个簇</option><option value="all">全部已归组</option><option value="missing">无合法入口</option></select>
 <select id="prV" aria-label="视觉簇"></select><select id="prE" aria-label="预测簇"></select>
 <button id="prClear">清空筛选</button></div>
 <p id="prCount"></p>
 <div class="prGrid"><article>
 <p><b style="color:#ff776b">■ 误判能走</b>　<b style="color:#63baff">■ 误判受阻</b>　<b style="color:#ffd571">■ 其他匹配</b>　青色为跳台 · 黄点为落点 · 白框为选中格</p>
 <canvas id="prMap"></canvas></article>
 <article><div class="row"><h2 id="prTitle"></h2><button id="prPrev">上一格</button><button id="prNext">下一格</button></div>
 <div id="prDetail"></div><div class="scroll" id="prTable"></div><p id="prVotes"></p>
 <h2>按图块查看 · 匹配格数</h2><p>点击缩略图定位，重复点击可轮换相同图块。地图可直接点选内部格。</p><div id="prList"></div></article></div>
 <p>预测来自 2,000 步训练的冻结模型。方向版逐方向选择受阻、走一步、跳两步中概率最高的一项。静态版以 50% 二分。簇内多数按当前样本范围的三个地图合计，平票不判偏离。各空间簇号独立。实测为模拟器逐入口重置试验，未用于训练，也不表示随机探索到达过该位置。地图最外圈不计入分析。</p></section>`
 const pick=(id,items)=>$(id).innerHTML=items.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('')
 pick('prRegion',[2,1,3].map(i=>[i,places[i]]))
 let hop,data,domain,scope,setsByMap,members,selected,region,board,groups,stats
 const dirs='ABCD',color=x=>x.jump?'#29ded0':x.pass?'#ff5947':x.block?'#41acff':'#ffcc40'
 const tile=x=>board.map[x.y*board.w+x.x]
 const paint=(el,ids,w,s)=>{
  el.width=w*s;el.height=ids.length/w*s
  const c=el.getContext('2d');c.imageSmoothingEnabled=false;tiles(c,ids,w,s,0,0);return c
 }
 function initData(){
  hop=$('prPhysics').value==='hop'
  domain=$('prGame').value;data=(hop?DATA.directional:DATA.probes)[domain];scope=+$('prScope').value
  const allowJump=hop&&scope===14
  for(const option of Array.from($('prFilter').options).slice(0,4))option.disabled=!allowJump
  if($('prFilter').selectedOptions[0].disabled)$('prFilter').value='error'
  const summary=data.summary
  const reverse=data.actions.map(([dy,dx])=>data.actions.findIndex(([y,x])=>x===-dx&&y===-dy))
  let reverseErrors=0,reverseTests=0
  $('prSummary').textContent=hop?'尼比市随机训练遇到 '+summary.train.counts[2]+' 次跳跃。测试内圈 '+summary.trials+' 次实测中，跳跃 '+summary.jumps+' 次，命中 '+summary.hits+' 次，漏判 '+(summary.jumps-summary.hits)+' 次，误报 '+(summary.predicted-summary.hits)+' 次。跳台按被跨过的格子定位。部分实测按已知结果归组，跳跃按方向分簇，缺测不计为阻挡。':'旧版不含跳跃，部分实测只归入唯一匹配的完整簇。'
  stats=[{},{}];setsByMap=[[],[],[],[]]
  let n=0,blocked=0,hops=0
  for(const r of data.rows){
   const [map,y,x,v,e]=r,p=r.slice(6,10),a=r.slice(10,14),g=r[scope]
   const j=hop?r.slice(15,19):[0,0,0,0]
   const guess=p.map((m,i)=>{const probs=[1-m,m-j[i],j[i]];return hop?probs.indexOf(Math.max(...probs)):+(m>=.5)})
   const item={map,y,x,v,e,g,p,a,j,guess,jump:a.includes(2),
    miss:a.some((b,i)=>b===2&&guess[i]!==2),falseJump:a.some((b,i)=>b>=0&&b!==2&&guess[i]===2),
    pass:a.some((b,i)=>b===0&&guess[i]>0),block:a.some((b,i)=>b>0&&guess[i]===0)}
   const back=reverse[a.indexOf(2)]
   item.reverse=item.jump&&a[back]===0&&guess[back]>0
   if(item.jump&&a[back]===0)reverseTests++
   if(item.reverse)reverseErrors++
   setsByMap[map].push(item)
   if(g<0)continue
   n++;blocked+=+(g===0);hops+=+item.jump
   ;[v,e].forEach((k,i)=>{const counts=stats[i][k]??={};counts[g]=(counts[g]||0)+1})
  }
  if(hop)$('prSummary').textContent+=' 反向受阻却预测可移动 '+reverseErrors+' / '+reverseTests+'。'
  const metrics=scope===5?data.scores:data.extended
  $('prStats').innerHTML='<div>归组格数　<strong>'+n+' / '+data.rows.length+'</strong><br>受阻 '+blocked+' · 步行 '+(n-blocked-hops)+' · 跳台 '+hops+'</div>'+metrics.map(([a,b],i)=>'<div>'+['视觉 × 预测','视觉 × 实测','预测 × 实测'][i]+'<br><strong>AMI '+a.toFixed(3)+'</strong>　ARI '+b.toFixed(3)+'</div>').join('')
  ;['prV','prE'].forEach((id,i)=>pick(id,[['',i?'全部预测簇':'全部视觉簇'],...Array.from(new Set(data.rows.map(r=>r[3+i]))).sort((a,b)=>a-b).map(k=>[k,(i?'E':'V')+k])]))
  filter()
 }
 function filter(){
  region=+$('prRegion').value;board=DATA.sets[domain][region]
  const f=$('prFilter').value
  members=setsByMap[region].filter(o=>{
   if(['prV','prE'].some((id,i)=>$(id).value!==''&&+$(id).value!==[o.v,o.e][i]))return false
   if(f==='missing')return o.a.every(b=>b<0)
   if(o.g<0)return false
   const [v,e]=[o.v,o.e].map((k,i)=>stats[i][k][o.g]<Math.max(...Object.values(stats[i][k])))
   return {reverse:o.reverse,jump:o.jump,miss:o.miss,falseJump:o.falseJump,error:o.pass||o.block||o.miss||o.falseJump,pass:o.pass,block:o.block,v,e,both:v&&e,all:true}[f]
  })
  groups=new Map()
  for(const o of members){const id=tile(o);if(!groups.has(id))groups.set(id,[]);groups.get(id).push(o)}
  $('prCount').textContent=places[region]+' · '+members.length+' 格 / '+groups.size+' 种图块　误判能走 '+members.filter(o=>o.pass).length+' 格　误判受阻 '+members.filter(o=>o.block).length+' 格　漏跳 '+members.filter(o=>o.miss).length+' 格　误报跳跃 '+members.filter(o=>o.falseJump).length+' 格'
  exportRows=[['地图','行','列','图块','视觉簇','预测簇','实测簇','预测A','预测B','预测C','预测D','实测A','实测B','实测C','实测D','跳跃A','跳跃B','跳跃C','跳跃D'],...members.map(o=>[places[region],o.y,o.x,tile(o),o.v,o.e,o.g,...o.p,...o.a,...o.j])]
  const list=$('prList');list.replaceChildren()
  for(const [id,group] of [...groups].sort((a,b)=>b[1].length-a[1].length)){
   const b=document.createElement('button'),c=document.createElement('canvas')
   paint(c,[id],1,48);b.append(c,'#'+id+' ×'+group.length);b.dataset.id=id
   b.onclick=()=>select(group[(group.indexOf(selected)+1)%group.length]);list.append(b)
  }
  select(members[0])
 }
 function select(o){
  selected=o
  const s=16,m=$('prMap'),c=paint(m,board.map,board.w,s)
  c.fillStyle='#03091685';c.fillRect(0,0,m.width,m.height)
  for(const b of members){c.fillStyle=color(b)+'d0';c.fillRect(b.x*s,b.y*s,s,s)}
  for(const b of $('prList').children)b.classList.toggle('chosen',!!o&&+b.dataset.id===tile(o))
  $('prNext').disabled=$('prPrev').disabled=!members.length
  $('prTable').innerHTML=$('prVotes').textContent=$('prDetail').innerHTML=''
  if(!o){$('prTitle').textContent='没有匹配格，请调整筛选';return}
  c.strokeStyle='white';c.lineWidth=3;c.strokeRect(o.x*s-1,o.y*s-1,18,18)
  $('prTitle').textContent='图块 #'+tile(o)+' · 行 '+o.y+' 列 '+o.x+(members.includes(o)?'':' · 筛选外')
  $('prDetail').innerHTML='<canvas id="prTile"></canvas><canvas id="prPatch"></canvas><div>视觉 V'+o.v+'　预测 E'+o.e+'<br>实测 '+o.a.map(b=>b<0?'—':b).join('')+'<br>归组 '+(o.g<0?'未归组':o.g===15?'步行':o.g===0?'受阻':'跳台 · '+dirs[o.a.indexOf(2)])+'<br>已测 '+o.a.filter(b=>b>=0).length+' / 4 向</div>'
  paint($('prTile'),[tile(o)],1,80)
  const ctx=paint($('prPatch'),Array.from({length:25},(_,i)=>{const x=o.x+i%5-2,y=o.y+Math.floor(i/5)-2;return x<0||x>=board.w?-1:board.map[y*board.w+x]??-1}),5,24)
  ctx.strokeStyle='white';ctx.lineWidth=2;ctx.strokeRect(48,48,24,24)
  if(o.jump){
   const [dy,dx]=data.actions[o.a.indexOf(2)]
   c.strokeStyle='#fff180';c.lineWidth=2
   c.beginPath();c.moveTo((o.x+.5-dx)*s,(o.y+.5-dy)*s);c.lineTo((o.x+.5+dx)*s,(o.y+.5+dy)*s);c.stroke()
   c.fillStyle='#fff180';c.beginPath();c.arc((o.x+.5+dx)*s,(o.y+.5+dy)*s,4,0,2*Math.PI);c.fill()
   $('prTitle').textContent+=' · 落点 ('+(o.y+dy)+'，'+(o.x+dx)+')'
  }
  $('prTable').innerHTML='<table><tr><th>动作</th><th>受阻</th><th>步行</th><th>跳跃</th><th>实测</th><th>核对</th></tr>'+o.a.map((b,i)=>{
   const [dy,dx]=data.actions[i],arrow=dy===1?'↓':dy===-1?'↑':dx===1?'→':'←',err=b>=0&&o.guess[i]!==b
   return '<tr><td>'+dirs[i]+' '+arrow+'</td>'+[1-o.p[i],o.p[i]-o.j[i],o.j[i]].map(q=>'<td>'+(q*100).toFixed(1)+'%</td>').join('')+'<td>'+['—','受阻','走一格','跳两格'][b+1]+'</td><td style="color:'+(err?'#ff847e':'#adbbca')+'">'+(b<0?'起点不可站立':err?'误判':'一致')+'</td></tr>'
  }).join('')+'</table>'
  $('prVotes').textContent=[o.v,o.e].map((k,i)=>{const q=stats[i][k]||{};return (i?'E':'V')+k+' 内同实测簇 '+(q[o.g]||0)+' / '+Object.values(q).reduce((a,b)=>a+b,0)}).join('　')
 }
 $('prMap').onclick=e=>{
  const m=$('prMap'),box=m.getBoundingClientRect(),x=Math.floor((e.clientX-box.left)*board.w/box.width),y=Math.floor((e.clientY-box.top)*board.h/box.height)
  const o=setsByMap[region].find(o=>o.x===x&&o.y===y);if(o)select(o)
 }
 if(!DATA.directional){$('prPhysics').value='static';$('prPhysics').disabled=true}
 $('prPhysics').onchange=()=>{$('prFilter').value=$('prPhysics').value==='hop'?'jump':'error';initData()}
 for(const id of ['prGame','prScope'])$(id).onchange=initData
 for(const id of ['prRegion','prFilter','prV','prE'])$(id).onchange=filter
 $('prClear').onclick=()=>{$('prFilter').value='all';$('prV').value=$('prE').value='';filter()}
 for(const [id,step] of [['prNext',1],['prPrev',-1]])$(id).onclick=()=>select(members[(members.indexOf(selected)+step+members.length)%members.length])
 $('footer').textContent='三种聚类 · 导出当前筛选结果。坐标从 0 开始，实测 −1 缺失，0 受阻，1 步行，2 跳跃。黄点为落点。'
 initData()
}
