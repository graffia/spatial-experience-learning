let policies,comparisonData
const longColors=['#65c6ff','#b5f46b']
function openLong(){
 const feedback=tab==='feedback'
 comparisonData=feedback?DATA.feedback:DATA.long
 policies=feedback?['原主动探索','视觉反馈探索']:['随机探索','主动探索']
 if(!comparisonData.poke_1){$('long').textContent='请先运行 python -m spatial.longrun 并重新生成页面。';return}
 $('long').innerHTML=`<section class="pad">
 <div class="row"><h2>连续 10,000 步 · 探索策略对比</h2>
 <div class="longLegend"><strong style="color:#65c6ff">━ ${policies[0]}</strong><strong style="color:#b5f46b">━ ${policies[1]}</strong></div>
 <select id="longArea" aria-label="实验地图"></select>
 <select id="longMetric" aria-label="准确率范围"><option value="accuracy">各自未探索格</option><option value="matched">共同未探索格</option></select>
 <label><input id="longAverage" type="checkbox">六图平均曲线</label>
 <label><input id="logScale" type="checkbox">展开前期</label></div>
 <div class="duo longPlot"><article><h2>未探索区域 · 通行预测准确率</h2><canvas id="unseenChart"></canvas><div id="unseenNumbers"></div></article>
 <article><h2>实际探索覆盖率</h2><canvas id="coverageChart"></canvas><div id="coverageNumbers"></div></article></div>
 <div class="row"><output id="longPosition"></output><span class="hint">点击曲线或拖动时间轴查看两种策略同一步的状态</span>
 <select id="layer"><option value="seen">实际探索轨迹</option><option value="prediction">未探索格预测</option></select></div>
 <input type="range" min="0" id="longSeek" aria-label="观察步数">
 <p id="longHint"></p></section>
 <div class="duo">${policies.map((p,i)=>'<article><div class="row"><strong style="--c:'+longColors[i]+'">'+p+'</strong><span id="longStats'+i+'"></span></div><canvas id="longMap'+i+'"></canvas></article>').join('')}</div>
 <section class="pad"><h2>六张地图 · 第 10,000 步</h2><div class="scroll" id="longTable"></div></section>`
 const entries=Object.entries(comparisonData)
 const title=key=>{const [d,a]=key.split('_');return editions[d]+' · '+places[a]}
 options('longArea',entries.map(([key])=>[key,title(key)]))
 $('longArea').value='firered_2'
 $('longSeek').max=entries[0][1].records.length/2-1
 $('longSeek').value=$('longSeek').max
 for(const id of ['longArea','longMetric','longAverage','logScale','layer','longSeek'])$(id).oninput=drawLong
 $('longTable').innerHTML='<table><tr><th>地图</th><th>策略</th><th>尝试格数</th><th>覆盖率</th><th>未探索准确率</th><th>共同未探索准确率</th><th>共同剩余格</th></tr>'+entries.flatMap(([key,m])=>m.records.slice(-2).map((r,i)=>'<tr><td>'+title(key)+'</td><td style="color:'+longColors[i]+'">'+policies[i]+'</td><td>'+r.covered+' / '+m.total+'</td><td>'+pct(r.coverage)+'</td><td>'+pct(r.accuracy)+'</td><td>'+pct(r.matched)+'</td><td>'+r.common+'</td></tr>')).join('')+'</table>'
 exportRows=[['地图','策略','步数','已尝试格','实际覆盖率','未探索格','未探索准确率','共同未探索格','共同未探索准确率'],...entries.flatMap(([key,m])=>m.records.map(r=>[title(key),r.mode,r.step,r.covered,r.coverage,r.unseen,r.accuracy,r.common,r.matched]))]
 $('footer').textContent='同图同起点，连续执行 10,000 次动作，碰壁也计一步。尝试进入过的地图内格子计入覆盖，未尝试格包含不可达区域。共同未探索格为两策略均未尝试的格子。初始无经验时不计准确率。每图一对轨迹。'
 if(feedback){
  $('longAverage').checked=true
  $('longMetric').value='matched'
  $('footer').textContent='视觉反馈探索按单图纹理聚类，用已定位的动作位移更新同簇预测，并据此选择同距离目标。'+$('footer').textContent
 }
 drawLong()
}
function drawLong(){
 if(!$('longArea'))return
 const key=$('longArea').value,[d,a]=key.split('_'),data=comparisonData[key],m=DATA.sets[d][a]
 const n=+$('longSeek').value,step=data.records[2*n].step,metric=$('longMetric').value
 const current=data.records.slice(2*n,2*n+2),log=$('logScale').checked
 const average=$('longAverage').checked
 const series=average?data.records.map((r,i)=>{
  const out={step:r.step}
  for(const f of ['coverage',metric]){
   const nums=Object.values(comparisonData).map(v=>v.records[i][f]).filter(v=>v!=null)
   out[f]=nums.length?nums.reduce((a,b)=>a+b,0)/nums.length:null
  }
  return out
 }):data.records
 $('longPosition').textContent='第 '+step.toLocaleString()+' 步 / 10,000'
 const format=x=>x==null?'—':pct(x)
 function graph(id,field,caption){
  const [c,w,h]=canvas(id)
  const X=t=>42+(w-73)*(log?Math.log1p(t)/Math.log1p(10000):t/10000)
  const Y=v=>14+(h-44)*(1-v)
  c.font='11px Consolas';c.fillStyle='#bac6d6'
  for(const v of [0,.25,.5,.75,1]){
   c.fillText(v*100+'%',6,Y(v)+4);c.strokeStyle='#2d3949';c.beginPath();c.moveTo(42,Y(v));c.lineTo(w-31,Y(v));c.stroke()
  }
  c.textAlign='center'
  for(const t of log?[0,10,100,1000,10000]:[0,2500,5000,7500,10000])c.fillText(t,X(t),h-8)
  c.strokeStyle='#ffffff80';c.beginPath();c.moveTo(X(step),8);c.lineTo(X(step),h-28);c.stroke()
  for(let j=0;j<2;j++){
   c.lineWidth=2;c.strokeStyle=c.fillStyle=longColors[j];c.setLineDash(j?[6,3]:[]);c.beginPath()
   series.forEach((r,i)=>{if(i%2===j&&r[field]!=null)c.lineTo(X(r.step),Y(r[field]))})
   c.stroke();c.setLineDash([])
   const value=series[2*n+j][field]
   if(value!=null){c.beginPath();c.arc(X(step),Y(value),4,0,7);c.fill()}
  }
  $(caption).innerHTML=series.slice(2*n,2*n+2).map((r,i)=>'<strong style="--c:'+longColors[i]+'">'+policies[i]+' '+format(r[field])+'</strong>').join('　　 ')
  $(id).onclick=e=>{
   let dist=Infinity
   data.records.forEach((r,i)=>{const v=Math.abs(X(r.step)-e.offsetX);if(v<dist){dist=v;$('longSeek').value=Math.floor(i/2)}})
   drawLong()
  }
 }
 graph('unseenChart',metric,'unseenNumbers');graph('coverageChart','coverage','coverageNumbers')
 const pred=$('layer').value==='prediction'
 $('longHint').textContent=(average?'曲线为六图等权平均，下方为所选地图。':'')+(pred?'未尝试格 · 青色预测可走，橙色预测受阻。':'彩色格为尝试过的目标，白点为当前位置。')+
  '　共同未探索 '+current[0].common+' 格。'+(data.exhausted!=null?policies[1]+'第 '+data.exhausted+' 步后未发现可达新目标，继续随机行走。':'')
 for(let i=0;i<2;i++){
  const [c,w,h]=canvas('longMap'+i),s=Math.min((w-8)/m.w,(h-8)/m.h),x=(w-s*m.w)/2,y=(h-s*m.h)/2
  tiles(c,m.map,m.w,s,x,y)
  c.fillStyle='#08132185';c.fillRect(x,y,s*m.w,s*m.h)
  const bits=atob(data.maps[i][n])
  data.first[i].forEach((first,j)=>{
   if(pred?(first<=step||!step):first>step)return
   c.fillStyle=pred?((bits.charCodeAt(j>>3)&(128>>(j%8)))?'#39e9dba8':'#ff9848a8'):longColors[i]+'c0'
   c.fillRect(x+j%m.w*s,y+Math.floor(j/m.w)*s,s,s)
  })
  const at=data.paths[i][step]
  c.beginPath();c.arc(x+(at%m.w+.5)*s,y+(Math.floor(at/m.w)+.5)*s,4,0,7);c.fillStyle='white';c.fill();c.strokeStyle='#121a2b';c.stroke()
  $('longStats'+i).textContent='已尝试 '+current[i].covered+' 格 · 未探索 '+current[i].unseen+' 格'
 }
}
