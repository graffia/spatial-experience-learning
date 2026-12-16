function openEffects(){
 const el=$('effects')
 el.innerHTML=`<section class="pad"><div class="row"><h2>视觉 × 动作效果</h2>
 <select id="efDomain"><option value="firered">火红版</option><option value="poke">红版</option></select>
 <select id="efPolicy"><option value="active">主动探索</option><option value="random">随机探索</option></select>
 <select id="efSpace"><option value="texture">纹理</option><option value="rgb">RGB</option></select>
 <select id="efStep">${[0,100,1000,10000].map(t=>'<option '+(t===10000?'selected':'')+'>'+t+'</option>')}</select> 步 / 地图
 <select id="efTile" aria-label="图块"></select></div>
 <p id="efStats"></p><div id="efInfo" class="row"></div>
 <div class="duo"><article><h2 id="efLeft"></h2><p id="efGuess"></p><div id="efVisual" class="row"></div></article>
 <article><h2 id="efRight"></h2><p>同一效果簇中，优先展示视觉距离最远的 16 种。</p><div id="efAction" class="row"></div></article></div>
 <h2>全部图块 · 点击切换</h2><p id="efLegend"></p><div id="efAll" class="row"></div>
 <p>三张测试地图合并统计。视觉簇固定，动作簇按当前步数独立拟合，编号不跨阶段对应。只采用能唯一对齐的视野且目标在图内的记录。灰色表示缺少有效经验。</p></section>`
 if(!DATA.effects.active){el.textContent='请先生成万步探索记录';return}
 function draw(reset=false){
  const d=$('efDomain').value, t=+$('efStep').value, f=DATA.effects[$('efPolicy').value][d][t]
  const space=spaces[$('efSpace').value], visual=i=>space.group[tileIndex.get(i)]
  const ids=items.filter(r=>r.areas.some(a=>a.startsWith(d+':')&&!a.endsWith(':0'))).map(r=>r.id)
  const known=ids.filter(i=>f[i]),group=i=>f[i]?.[0],groups=[...new Set(known.map(group))]
  const sum=a=>a.reduce((x,y)=>x+y,0),n=i=>f[i]?sum(f[i][1].flat()):0
  $('footer').textContent='CSV 导出当前策略、版本和阶段的图块统计。视觉簇使用两版全部地图，效果簇来自原始万步轨迹。'
  exportRows=[['版本','策略','每图步数','图块','视觉空间','视觉簇','效果簇','有效次数','沿动作位移次数'],...ids.map(i=>[d,$('efPolicy').value,t,i,$('efSpace').value,visual(i)+1,f[i]?group(i)+1:'',n(i),f[i]?sum(f[i][1].map(a=>a[7])):0])]
  const rate=i=>sum(f[i][1].map(a=>a[7]))/n(i)
  const color=i=>f[i]?colors[group(i)%colors.length]:'#677281'
  if(reset){
   options('efTile',ids.map(i=>[i,'#'+i]))
   const split=known.filter(i=>known.some(j=>visual(i)===visual(j)&&group(i)!==group(j)))
   $('efTile').value=(split.length?split:ids.slice()).sort((a,b)=>n(b)-n(a))[0]
  }
  const id=+$('efTile').value,dist=distances(space.z,tileIndex.get(id)),delta=i=>dist[tileIndex.get(i)]
  const peers=ids.filter(i=>i!==id&&visual(i)===visual(id)).sort((a,b)=>delta(a)-delta(b))
  const other=peers.filter(i=>f[i])
  const breakdown=list=>groups.map(g=>'E'+(g+1)+' · '+list.filter(i=>group(i)===g).length+' 种').join('　')
  $('efStats').textContent=known.length+' / '+ids.length+' 种图块有经验　·　'+sum(known.map(n))+' / '+3*t+' 次有效交互　·　'+groups.length+' 个效果簇'
  function card(i){
   const b=document.createElement('button')
   b.style.borderBottom='4px solid '+color(i)
   if(i===id)b.className='activeTile'
   b.title='#'+i+' · V'+(1+visual(i))+' · '+n(i)+' 次'+(f[i]?' · 沿动作位移 '+pct(rate(i)):'')
   b.append(thumb(items[tileIndex.get(i)]),'#'+i)
   b.onclick=()=>{$('efTile').value=i;draw()}
   return b
  }
  const info=$('efInfo')
  info.replaceChildren(card(id),'V'+(visual(id)+1)+' → '+(f[id]?'E'+(1+group(id))+'　沿动作位移 '+pct(rate(id))+'　共 '+n(id)+' 次':'尚无有效经验'))
  if(f[id])f[id][1].forEach((a,k)=>{
   const s=document.createElement('span')
   s.textContent='A'+k+' 位移 '+a[7]+' / '+sum(a)
   info.append(s)
  })
  $('efLeft').textContent='同视觉簇 V'+(1+visual(id))+' · '+peers.length+' 种其他图块'
  $('efGuess').textContent=other.length?'排除自身后，同簇经验分布　'+breakdown(other):'还没有其他同簇图块的有效经验'
  $('efVisual').replaceChildren(...peers.map(card))
  $('efRight').textContent=f[id]?'同效果簇 E'+(1+group(id)):'效果待观察'
  $('efAction').replaceChildren(...known.filter(i=>i!==id&&group(i)===group(id)).sort((a,b)=>delta(b)-delta(a)).slice(0,16).map(card))
  $('efLegend').innerHTML=groups.map(g=>{
   const list=known.filter(i=>group(i)===g)
   return '<span style="color:'+color(list[0])+'">E'+(g+1)+' · '+list.length+' 种 · 平均沿动作位移 '+pct(sum(list.map(rate))/list.length)+'</span>'
  }).join('　')+'　灰色 · '+(ids.length-known.length)+' 种'
  $('efAll').replaceChildren(...ids.sort((a,b)=>visual(a)-visual(b)).map(card))
 }
 el.querySelectorAll('select').forEach(s=>s.onchange=()=>draw(s.id==='efDomain'))
 draw(true)
}
