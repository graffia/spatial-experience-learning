function seedStats(values,critical){
 const n=values.length,mean=values.reduce((a,b)=>a+b,0)/n
 const margin=critical*Math.sqrt(values.reduce((s,x)=>s+(x-mean)**2,0)/(n*(n-1)))
 return {mean,lo:mean-margin,hi:mean+margin}
}
function openSeeds(){
 const d=DATA.seeds
 if(!d){$('seeds').textContent='请运行 python -m spatial.seed_report 后重新生成页面。';return}
 $('seeds').innerHTML=`<section class="pad"><div class="row"><h2>配对实验 · ${d.seeds.length} 个种子</h2>
 <select id="seedMap" aria-label="地图"></select><select id="seedMetric" aria-label="计分范围"><option value="1">共同未探索格</option><option value="2">各自未探索格</option></select>
 <label><input id="seedDiff" type="checkbox">只看反馈增益</label></div>
 <p><b style="color:#65c6ff">━ 原主动探索</b>　<b style="color:#b5f46b">━ 视觉反馈探索</b>　阴影为均值的 95% 置信区间。点击曲线选择步数。</p>
 <div class="duo">${['覆盖率','未探索区域预测准确率'].map((v,i)=>'<article><h2>'+v+'</h2><canvas id="seedPlot'+i+'"></canvas><div id="seedValue'+i+'"></div></article>').join('')}</div>
 <div class="row"><h2 id="seedTime"></h2><input type="range" min="0" max="${d.steps.length-1}" value="${d.steps.indexOf(1000)}" id="seedRange" aria-label="步数"></div>
 <div class="scroll" id="seedTable"></div></section>`
 options('seedMap',[['all','六图等权平均'],...Object.keys(d.maps).map(k=>{const [v,r]=k.split('_');return [k,editions[v]+' · '+places[r]]})])
 for(const id of ['seedMap','seedMetric','seedRange','seedDiff'])$(id).oninput=drawSeeds
 $('footer').textContent='同图同起点，每次运行 10,000 步。先按地图等权平均，再按种子计算双侧 t 区间。增益为反馈减原策略，单位为百分点。区间逐步计算，未做多重比较校正。横轴为对数步数。'
 drawSeeds()
}
function drawSeeds(){
 const d=DATA.seeds
 if(!d)return
 const key=$('seedMap').value,maps=key==='all'?Object.values(d.maps):[d.maps[key]]
 const at=+$('seedRange').value,diff=$('seedDiff').checked,k=+$('seedMetric').value
 const pp=v=>(v>0?'+':'')+(100*v).toFixed(2)
 const range=(s,fmt)=>fmt(s.mean)+' ['+fmt(s.lo)+', '+fmt(s.hi)+']'
 $('seedTime').textContent='第 '+d.steps[at]+' 步'
 exportRows=[['地图','步数','指标','原策略','反馈','增益','增益下限95','增益上限95','胜','平','负']]
 const rows=d.seeds.map(s=>[s])
 for(const [i,metric] of [0,k].entries()){
  const series=d.steps.map((step,j)=>{
   const [a,b]=[0,1].map(p=>d.seeds.map((_,r)=>maps.reduce((s,m)=>s+m[r][p][j][metric],0)/maps.length))
   const delta=b.map((v,r)=>v-a[r]),stats=[a,b,delta].map(v=>seedStats(v,d.critical))
   const wins=delta.filter(v=>v>1e-10).length,loss=delta.filter(v=>v< -1e-10).length,tie=delta.length-wins-loss
   exportRows.push([key,step,['覆盖','共同未探索','各自未探索'][metric],stats[0].mean,stats[1].mean,stats[2].mean,stats[2].lo,stats[2].hi,wins,tie,loss])
   if(j===at){
    rows.forEach((row,r)=>row.push(pct(a[r]),pct(b[r]),pp(delta[r])))
    $('seedValue'+i).innerHTML='原策略　'+range(stats[0],pct)+'<br>反馈　　'+range(stats[1],pct)+'<br><b>增益　　'+range(stats[2],pp)+' 个百分点</b><br>'+wins+' 胜 · '+tie+' 平 · '+loss+' 负'
   }
   return stats
  })
  const id='seedPlot'+i,[c,w,h]=canvas(id),lines=diff?[2]:[0,1]
  const X=t=>45+(w-80)*Math.log10(t)/4
  const limit=diff?Math.max(.05,Math.ceil(Math.max(...series.map(s=>Math.max(Math.abs(s[2].lo),Math.abs(s[2].hi))))*20)/20):1
  const Y=v=>14+(h-44)*(1-v/limit)/(diff?2:1)
  c.font='11px Consolas'
  for(let j=0;j<=4;j++){
   const v=limit*(1-j/(diff?2:4))
   c.fillStyle='#bac6d6';c.fillText(+(v*100).toFixed(1)+(diff?'':'%'),2,Y(v)+4)
   c.strokeStyle=v===0?'#8593a5':'#303c4b';c.beginPath();c.moveTo(45,Y(v));c.lineTo(w-35,Y(v));c.stroke()
   c.fillText(10**j,X(10**j)-6,h-8)
  }
  for(const p of lines){
   const color=['#65c6ff','#b5f46b','#ffae63'][p]
   c.fillStyle=color+'35';c.beginPath()
   for(const side of ['hi','lo'])for(let j=0;j<series.length;j++){
    const n=side==='hi'?j:series.length-1-j
    c.lineTo(X(d.steps[n]),Y(series[n][p][side]))
   }
   c.fill();c.strokeStyle=color;c.lineWidth=2;c.beginPath()
   series.forEach((s,j)=>c.lineTo(X(d.steps[j]),Y(s[p].mean)));c.stroke()
  }
  c.strokeStyle='#ffffff90';c.lineWidth=1;c.beginPath();c.moveTo(X(d.steps[at]),10);c.lineTo(X(d.steps[at]),h-28);c.stroke()
  $(id).onclick=e=>{$('seedRange').value=d.steps.reduce((a,t,j)=>Math.abs(X(t)-e.offsetX)<Math.abs(X(d.steps[a])-e.offsetX)?j:a,0);drawSeeds()}
 }
 $('seedTable').innerHTML='<table><tr><th>基础种子</th><th>原覆盖</th><th>反馈覆盖</th><th>增益</th><th>原准确率</th><th>反馈准确率</th><th>增益</th></tr>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>'
}
