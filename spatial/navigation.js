const navRobot=[".....###.....", ".....#w#.....", "....#####....", "..###yyy###..", ".#wyyyyyyyy#.", ".#y#######y#.", "#yy#w###w#yy#", "#oy#w###w#yo#", ".#y#######y#.", ".#oyyyyyyyo#.", "..###ooo###..", "....##y##....", ".....#y#.....", "......#......"]
function drawAgent(c,x,y,size){
 const scale=size/28,ink={'#':'#091020',y:'#ffde48',o:'#f68b22',w:'#fff'}
 for(let j=0;j<navRobot.length;j++)for(let i=0;i<navRobot[j].length;i++){
  const color=ink[navRobot[j][i]]
  if(!color)continue
  c.fillStyle=color
  const a=x+(2*i-13)*scale,b=y+(2*j-14)*scale
  c.fillRect(Math.round(a),Math.round(b),Math.round(a+2*scale)-Math.round(a),Math.round(b+2*scale)-Math.round(b))
 }
}
function navBoard(maps,id){
 if(+id)return maps[id]
 const {w,h}=maps[2],map=Array(4*w*h).fill(-1)
 for(const [r,y] of [[1,0],[2,2*h],[3,3*h]]){
  const m=maps[r]
  m.map.forEach((tile,i)=>map[(y+Math.floor(i/m.w))*w+(w-m.w)/2+i%m.w]=tile)
 }
 return {map,w,h:4*h}
}
function navView(board,[y,x]){
 return Array.from({length:25},(_,j)=>{
  const r=y+Math.floor(j/5)-2,c=x+j%5-2
  return r<0||c<0||r>=board.h||c>=board.w?-1:board.map[r*board.w+c]
 })
}
function navCoverage(board,trace){
 const first=new Int32Array(board.map.length).fill(-1),walked=new Set()
 const total=board.map.filter(v=>v>=0).length
 let seen=0
 const frames=trace.map(({actual:[y,x]},t)=>{
  walked.add(y*board.w+x)
  for(let r=Math.max(0,y-2);r<=Math.min(board.h-1,y+2);r++){
   for(let c=Math.max(0,x-2);c<=Math.min(board.w-1,x+2);c++){
    const i=r*board.w+c
    if(board.map[i]>=0&&first[i]<0){first[i]=t;seen++}
   }
  }
  return {seen,walked:walked.size}
 })
 return {first,frames,total}
}
let redrawNav=()=>{}
function openNavigation(){
 const el=$('navigation')
 if(!DATA.navigation){el.textContent='请先运行 python -m spatial.navigation';return}
 el.innerHTML=`<section class="pad">
 <div class="row"><h2>小视野导航 · 5×5</h2>
 <select id="navGame" aria-label="版本"><option value="poke">红版</option><option value="firered">火红版</option></select>
 <select id="navRoute" aria-label="路线"><option value="0">连续路线 · 1 号道路 → 常青市 → 2 号道路</option><option value="3">1 号道路</option><option value="2">常青市</option><option value="1">2 号道路</option></select>
 <select id="navSeed" aria-label="模型种子"></select><label><input type="checkbox" id="navTruth" checked> 显示真实位置</label></div>
 <p id="navSummary"></p>
 <div class="duo"><article><div class="row"><h2>全图探索</h2><label><input id="navFog" type="checkbox" checked> 暗化未看区域</label><span>黄色机器人 估计位置　白点 真实　红叉 碰撞　黄旗 终点</span></div>
 <div id="navCoverage"></div><canvas id="navMap"></canvas>
 <p>亮区为累计看过的格子，青框为当前 5×5 视野。分母含所选路线的全部地图格，剔除拼接留白。按实际视野去重，含起点。</p></article>
 <article><h2>当前局部视野</h2><canvas id="navLocal"></canvas><div id="navState"></div><div id="navMetrics"></div>
 <input type="range" min="0" id="navSeek" aria-label="回放进度">
 <div class="row"><button id="navStart">回起点</button><button id="navPrev">上一步</button><button id="navPlay">▶ 播放</button><button id="navNext">下一步</button><button id="navEnd">终点</button></div>
 <div class="row"><button id="navHit">跳到下次碰撞</button><button id="navAmb">跳到重复视野</button><select id="navSpeed" aria-label="每秒动作数"><option>4</option><option selected>10</option><option>25</option></select> 步 / 秒</div></article></div>
 <p>定位误差按行列偏差之和计。预计移动概率 ≥ 50% 时预测移动，否则预测静止。预计 ≥ 80% 却未移动记为意外碰撞。首次尝试未知格且概率在 30%–70%（含边界）时计作主动试探，这是按行为估算的次数。</p>
 <h2>冻结模型 · 同一起终点</h2><div class="scroll" id="navStats"></div>
 <p>起点坐标不传给模型。动态注意力网络只看当前 5×5 RGB，定位器将视野与静态全图匹配，并根据动作预测更新位置。A* 使用估计位置、目标和已积累的通行经验。连续图按道路对齐拼接，2 号道路以最北可达格为终点。最短步数仅供评估。</p></section>`
 options('navSeed',Object.keys(DATA.navigation.poke_0.runs).map(k=>[k,'模型 '+k]))
 let route,run,board,coverage,n=0
 const coord=p=>'('+p.join(', ')+')'
 function pause(){clearInterval(timer);timer=null;$('navPlay').textContent='▶ 播放'}
 function draw(){
  const r=run.trace[n],history=run.trace.slice(0,n+1),hits=history.filter(v=>v.collision)
  const real=$('navTruth').checked
  $('navSeek').value=n
  const [c,w,h]=canvas('navMap'),s=Math.min((w-20)/board.w,(h-56)/board.h)
  const x=(w-board.w*s)/2,y=13+(h-board.h*s)/2
  tiles(c,board.map,board.w,s,x,y)
  const {first,frames,total}=coverage,{seen,walked}=frames[n]
  $('navCoverage').innerHTML='<b>已看过 '+seen+' / '+total+' 格 · '+pct(seen/total)+'</b>　走过 '+walked+' 格 · '+pct(walked/total)+'<div class="navBar"><div style="width:'+100*seen/total+'%"></div></div>'
  if($('navFog').checked){
   c.fillStyle='#09121dea'
   first.forEach((t,i)=>{
    if(board.map[i]<0||(t>=0&&t<=n))return
    const a=x+i%board.w*s,b=y+Math.floor(i/board.w)*s
    c.fillRect(Math.round(a),Math.round(b),Math.round(a+s)-Math.round(a),Math.round(b+s)-Math.round(b))
   })
  }
  const xy=p=>[x+(p[1]+.5)*s,y+(p[0]+.5)*s]
  const [fx,fy]=xy(r.actual)
  c.strokeStyle='#52eaff';c.lineWidth=1.5;c.strokeRect(fx-2.5*s,fy-2.5*s,5*s,5*s)
  c.strokeStyle='#b5f46b';c.lineWidth=2;c.beginPath()
  for(const v of history)c.lineTo(...xy(v.estimate))
  c.stroke()
  c.strokeStyle='#ff6176'
  for(const v of hits){
   const [a,b]=xy(v.target),k=Math.max(2,s*.4)
   c.beginPath();c.moveTo(a-k,b-k);c.lineTo(a+k,b+k);c.moveTo(a+k,b-k);c.lineTo(a-k,b+k);c.stroke()
  }
  const [a,b]=xy(route.goal)
  c.fillStyle='#ffd55f';c.fillRect(a,b-16,2,16);c.fillRect(a,b-16,12,7)
  const marker=(p,radius,color,fill)=>{
   c.beginPath();c.arc(...xy(p),radius,0,2*Math.PI);c.strokeStyle=c.fillStyle=color
   if(fill)c.fill();else c.stroke()
  }
  const [px,py]=xy(r.estimate)
  drawAgent(c,px,py-21,32)
  marker(r.estimate,4,'#b5f46b',false)
  if(real)marker(r.actual,3,'white',true)
  const [l,lw,lh]=canvas('navLocal'),u=Math.min(lw,lh)/5,lx=(lw-u*5)/2
  tiles(l,navView(board,r.actual),5,u,lx,0)
  l.lineWidth=2;l.strokeStyle='#b5f46b';l.strokeRect(lx+2*u,2*u,u,u)
  drawAgent(l,lw/2,2.5*u,Math.min(42,u*.85))
  const count=k=>history.filter(v=>v[k]).length
  const metrics=[['定位误差',r.location_error+' 格'],['累计动作预测错误率',n?pct(count('action_error')/n):'—'],['意外碰撞',count('unexpected')+' 次'],['主动试探',count('probe')+' 次']]
  $('navMetrics').innerHTML=metrics.map(([k,v])=>'<div>'+k+'<br><b>'+v+'</b></div>').join('')
  const event=n===0?'起点':r.unexpected?'意外碰撞':r.collision?'碰撞':n===run.steps&&run.reached?'到达终点':'移动'
  $('navState').innerHTML='<b>第 '+n+' / '+run.steps+' 步　'+(n?'动作 '+'ABCD'[r.action]:'')+'　'+event+(r.probe?' · 试探':'')+(r.action_error?' · 预测错误':'')+'</b>　累计碰撞 '+hits.length+' 次<br>估计 '+coord(r.estimate)+(real?'　真实 '+coord(r.actual):'')+'　目标 '+coord(route.goal)+'<br>单帧匹配 '+r.matches+' 处 → 融合后 '+r.candidates+' 处　定位置信度 '+pct(r.confidence)+'<br>执行前预计沿动作移动 '+(n?pct(r.predicted):'—')+'　累计定位命中 '+pct(history.filter(v=>eq(v.actual,v.estimate)).length/history.length)
 }
 redrawNav=draw
 function seek(i){pause();n=Math.max(0,Math.min(run.steps,i));draw()}
 function play(){
  if(timer){pause();return}
  if(n===run.steps){n=0;draw()}
  $('navPlay').textContent='Ⅱ 暂停'
  timer=setInterval(()=>{n++;draw();if(n===run.steps)pause()},1000/+$('navSpeed').value)
 }
 function load(){
  const d=$('navGame').value,id=$('navRoute').value,seed=$('navSeed').value
  board=navBoard(DATA.sets[d],id)
  route=DATA.navigation[d+'_'+id];run=route.runs[seed]
  coverage=navCoverage(board,run.trace)
  $('navSeek').max=run.steps
  const runs=Object.values(route.runs),avg=k=>(runs.reduce((a,r)=>a+r[k],0)/runs.length).toFixed(1)
  $('navSummary').textContent='到达 '+runs.filter(r=>r.reached).length+'/'+runs.length+'　平均 '+avg('steps')+' 步 · 平均碰撞 '+avg('collisions')+' 次 · 最短 '+route.shortest+' 步　坐标为 (行, 列)，从 0 起算'
  const stats=[['模型种子','到达','总步数','碰撞次数','碰撞率','重复视野帧','定位命中','平均定位误差 / 格','动作预测错误率','意外碰撞','主动试探'],...Object.entries(route.runs).map(([k,v])=>[k,v.reached?'是':'否',v.steps,v.collisions,pct(v.collisions/v.steps),v.trace.filter(z=>z.matches>1).length,pct(v.accuracy),v.mae.toFixed(3),pct(v.action_error_rate),v.unexpected_collisions,v.probes])]
  $('navStats').innerHTML='<table>'+stats.map((line,j)=>'<tr'+(line[0]===seed?' style="color:#b5f46b"':'')+'>'+line.map(x=>j?'<td>'+x+'</td>':'<th>'+x+'</th>').join('')+'</tr>').join('')+'</table>'
  $('navHit').disabled=!run.collisions
  $('navAmb').disabled=!run.trace.some(r=>r.matches>1)
  exportRows=[['版本','路线','模型','步','动作','预计移动概率','实际行','实际列','估计行','估计列','碰撞','尝试行','尝试列','单帧匹配数','融合候选数','定位误差（格）','动作预测错误','意外碰撞','主动试探','已看格数','已走格数','地图总格','视野覆盖率','足迹覆盖率'],...run.trace.map((v,i)=>[d,id,seed,i,'ABCD'[v.action]||'',v.predicted,...v.actual,...v.estimate,+v.collision,...(v.target||['','']),v.matches,v.candidates,v.location_error,...[v.action_error,v.unexpected,v.probe].map(z=>z==null?'':+z),coverage.frames[i].seen,coverage.frames[i].walked,coverage.total,coverage.frames[i].seen/coverage.total,coverage.frames[i].walked/coverage.total])]
  seek(run.steps)
 }
 function jump(test){
  const next=run.trace.findIndex((v,i)=>i>n&&test(v))
  seek(next<0?run.trace.findIndex(test):next)
 }
 for(const id of ['navGame','navRoute','navSeed'])$(id).onchange=load
 $('navPlay').onclick=play;$('navStart').onclick=()=>seek(0);$('navEnd').onclick=()=>seek(run.steps)
 $('navNext').onclick=()=>seek(n+1);$('navPrev').onclick=()=>seek(n-1)
 $('navHit').onclick=()=>jump(v=>v.collision);$('navAmb').onclick=()=>jump(v=>v.matches>1)
 $('navFog').onchange=draw;$('navTruth').onchange=draw;$('navSeek').oninput=()=>seek(+$('navSeek').value)
 $('navSpeed').onchange=()=>{if(timer){pause();play()}}
 $('footer').textContent='碰撞按每次执行后实际位置未变计数。定位命中率含初始帧。重复视野帧表示仅凭当前画面有多个完全相同的位置。导出 CSV 保存当前路线与模型的逐步记录。'
 load()
}
