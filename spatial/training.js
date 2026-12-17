let redrawTraining=()=>{}
function trainingLayer(m,i,t){
 return m.first[2][i]<=t?3:m.first[1][i]<=t?2:m.first[0][i]<=t?1:0
}
function openTraining(){
 const el=$('training'),data=DATA.training
 if(!data){el.textContent='请先运行 python -m spatial.training_coverage';return}
 const keys=['poke','firered'],last=data.poke.frames.length-1
 const palette=['#253346','#3888b5','#ff9965','#a6e477']
 el.innerHTML=`<section class="pad"><div class="row"><h2>尼比市 · 训练经验采集</h2><strong id="trTime"></strong>
 <label><input id="trImage" type="checkbox" checked> 显示已观察的地图纹理</label></div>
 <p>按原始训练记录同步回放。每 30 步重新随机出生，累计覆盖保留。白框为 5×5 视野。</p>
 <div class="duo">${keys.map(k=>'<article><div class="row"><h2>'+editions[k]+'</h2><span id="trState'+k+'"></span></div><canvas id="trMap'+k+'"></canvas><div class="trCounts" id="trCount'+k+'"></div></article>').join('')}</div>
 <div class="row">${['未观察','仅看过','尝试未进入','走过'].map((v,i)=>'<span><b style="color:'+palette[i]+'">■</b> '+v+'</span>').join('')}
 <select id="trRate" aria-label="回放速度"><option value="10">10 步 / 秒</option><option value="30">30 步 / 秒</option><option value="80" selected>80 步 / 秒</option><option value="200">200 步 / 秒</option></select></div>
 <input type="range" min="0" max="${last}" value="0" id="trSeek" aria-label="采集步数">
 <div class="row"><button id="trRestart">起点</button><button id="trBack">上一步</button><button id="trToggle">▶ 播放</button><button id="trNext">下一步</button><button id="trReset">下一回合</button><button id="trLast">采集结束</button></div></section>`
 let n=0
 function draw(){
  $('trSeek').value=n
  $('trTime').textContent='第 '+data.poke.frames[n][1]+' 回合　'+n+' / '+last+' 步'
  for(const k of keys){
   const m=data[k],[pos,ep,act,reset,hits,...counts]=m.frames[n]
   const [c,w,h]=canvas('trMap'+k),s=Math.min((w-16)/m.w,(h-16)/m.h),x=(w-m.w*s)/2,y=(h-m.h*s)/2
   const texture=$('trImage').checked
   if(texture)tiles(c,m.map,m.w,s,x,y)
   for(let i=0;i<m.map.length;i++){
    const layer=trainingLayer(m,i,n),a=x+i%m.w*s,b=y+Math.floor(i/m.w)*s
    c.fillStyle=palette[layer]+(texture&&layer?'aa':'')
    c.fillRect(Math.round(a),Math.round(b),Math.round(a+s)-Math.round(a),Math.round(b+s)-Math.round(b))
   }
   const cx=x+(pos%m.w+.5)*s,cy=y+(Math.floor(pos/m.w)+.5)*s
   c.lineWidth=2;c.strokeStyle='white';c.strokeRect(cx-2.5*s,cy-2.5*s,5*s,5*s)
   drawAgent(c,cx,cy,Math.min(32,s*3))
   $('trState'+k).textContent=(act==null?'起点':'动作 '+'ABCD'[act])+'　碰撞 '+hits+' 次'
   $('trCount'+k).innerHTML=counts.map((v,i)=>'<div>'+['看过','尝试进入','走过'][i]+' '+v+' 格<br><b style="color:'+palette[i+1]+'">'+pct(v/m.map.length)+'</b></div>').join('')
  }
 }
 redrawTraining=draw
 function pause(){clearInterval(timer);timer=null;$('trToggle').textContent='▶ 播放'}
 function seek(t){pause();n=Math.min(last,Math.max(0,t));draw()}
 function play(){
  if(timer){pause();return}
  if(n===last)n=0
  const rate=+$('trRate').value,stride=Math.ceil(rate/30)
  $('trToggle').textContent='Ⅱ 暂停'
  timer=setInterval(()=>{n=Math.min(last,n+stride);draw();if(n===last)pause()},1000*stride/rate)
 }
 $('trImage').onchange=draw;$('trSeek').oninput=()=>seek(+$('trSeek').value)
 $('trRestart').onclick=()=>seek(0);$('trLast').onclick=()=>seek(last)
 $('trNext').onclick=()=>seek(n+1);$('trBack').onclick=()=>seek(n-1);$('trToggle').onclick=play
 $('trReset').onclick=()=>{const t=data.poke.frames.findIndex((r,i)=>i>n&&r[1]>data.poke.frames[n][1]);seek(t<0?last:t)}
 $('trRate').onchange=()=>{if(timer){pause();play()}}
 $('footer').textContent='分母为各自训练地图全部格子。看过统计动作前后的视野并集，尝试进入含受阻目标，走过包含每回合出生点。三项有重叠。模型随后离线拟合，训练轮次不增加地图覆盖。'
 exportRows=[['版本','步数','回合','动作','累计碰撞','看过','尝试进入','走过','总格数'],...keys.flatMap(k=>data[k].frames.map(([p,e,a,r,...v],t)=>[k,t,e,'ABCD'[a]||'',...v,data[k].map.length]))]
 draw()
}
