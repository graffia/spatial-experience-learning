function summarizeAttention(runs,region,key){
 const models=runs.map(r=>r.rows[region][key])
 const avg=v=>v.reduce((s,x)=>s+x,0)/v.length
 const stat=k=>avg(models.map(m=>m[k]))
 const accuracy=stat('accuracy')
 const sd=models.length>1?Math.sqrt(models.reduce((s,m)=>s+(m.accuracy-accuracy)**2,0)/(models.length-1)):null
 const actions=models[0].actions.map((a,i)=>{
  const rows=models.map(m=>m.actions[i])
  const out={n:a.n,accuracy:avg(rows.map(r=>r.accuracy))}
  for(const k of ['weights','spread','drop','loss','swapDrop','swapLoss'])
   out[k]=a[k].map((_,j)=>avg(rows.map(r=>r[k][j])))
  return out
 })
 return {accuracy,sd,actions,moved:stat('moved'),still:stat('still'),nll:stat('nll')}
}
function openAttention(){
 const root=$('attention')
 if(!DATA.attention){root.textContent='请运行 python -m spatial.attention 后生成页面';return}
 root.innerHTML=`<section class="pad">
 <div class="row"><h2>动作注意力与遮挡实验</h2>
 <select id="attGame" aria-label="版本"><option value="poke">红版</option><option value="firered">火红版</option></select>
 <select id="attRegion" aria-label="测试地图"></select>
 <select id="attSeed" aria-label="模型初始化"></select></div>
 <p id="attSummary"></p>
 <div class="scroll" id="attScores"></div>
 <div class="row attControls"><select id="attModel" aria-label="模型"><option value="scene">动态注意力</option><option value="fixed">固定位置注意力</option></select>
 <select id="attWeights" aria-label="注意力指标"><option value="weights">平均注意力</option><option value="spread">注意力随画面变化的标准差</option></select>
 <select id="attMask" aria-label="遮挡方式"><option value="swap">同位置随机替换 × 8</option><option value="mean">训练均值遮挡</option></select>
 <select id="attMetric" aria-label="遮挡指标"><option value="Drop">准确率下降</option><option value="Loss">负对数似然增加</option></select></div>
 <div id="attLegend"></div><div id="attCards"></div>
 <p id="attNote"></p>
 <details><summary>实验设计与解释</summary><p>训练时只输入 5×5 RGB 视野和匿名动作。旧网络按动作选择固定位置，新网络还会根据格子内容调整权重。两个网络共享训练数据、初始化种子、批次顺序和 30 轮训练预算。模型输出九种相对位移的概率。只有评估时使用实际位置变化。</p>
 <p>逐格替换输入后重新计算全部权重。随机替换取同地图、同动作的其他测试样本在相同位置的图块，平均八次。均值遮挡使用训练集平均图块。正值表示预测变差，负值表示改善。遮挡可能产生不自然的视野，不能单凭热力图推断因果。</p>
 <p>五次平均先在每次训练内按动作统计，再等权平均。表中标准差度量不同训练初始化的波动。热图的标准差度量同一模型在不同画面上的注意力变化。旧版 KNN 一行来自原始种子 42 的冻结回放。</p></details></section>`
 options('attRegion',[[0,'全部测试地图'],...[1,2,3].map(i=>[i,places[i]])])
 options('attSeed',[['all','五次训练平均'],...Object.keys(DATA.attention.poke).map(s=>[s,'种子 '+s])])
 for(const id of ['attGame','attRegion','attSeed','attModel','attWeights','attMask','attMetric'])$(id).onchange=drawAttention
 $('footer').textContent='相对坐标以视野中心为原点，行向下、列向右。轮廓框标示中心格。点击格子查看两种模型的精确值。CSV 包含两个模型和两种替换方式。'
 drawAttention()
}
function drawAttention(){
 const game=$('attGame').value,region=+$('attRegion').value,seed=$('attSeed').value
 const source=DATA.attention[game],runs=seed==='all'?Object.values(source):[source[seed]]
 const names={fixed:'固定位置注意力',scene:'动态注意力'}
 const models=Object.fromEntries(Object.keys(names).map(k=>[k,summarizeAttention(runs,region,k)]))
 const row=runs[0].rows[region],active=$('attModel').value,top=$('attWeights').value
 const accuracy=$('attMetric').value==='Drop',swap=$('attMask').value==='swap'
 const effect=swap?'swap'+$('attMetric').value:$('attMetric').value.toLowerCase()
 const sign=x=>(x>0?'+':'')+x.toFixed(2)
 const delta=(models.scene.accuracy-models.fixed.accuracy)*100
 $('attSummary').textContent='尼比市 2,000 条训练经验 · '+row.count+' 条冻结测试记录 · 动态相对固定的位移准确率变化 '+sign(delta)+' 个百分点'
 $('attScores').innerHTML='<table><tr><th>模型</th><th>位移准确率</th><th>训练间标准差</th><th>实际移动时</th><th>实际静止时</th><th>负对数似然 ↓</th></tr>'+
 Object.entries(models).map(([k,m])=>'<tr'+(k===active?' style="color:#b5f46b;background:#202e29"':'')+'><td>'+names[k]+'</td><td>'+pct(m.accuracy)+'</td><td>'+(m.sd===null?'—':pct(m.sd))+'</td><td>'+pct(m.moved)+'</td><td>'+pct(m.still)+'</td><td>'+m.nll.toFixed(3)+'</td></tr>').join('')+
 '<tr><td>旧版固定位置＋KNN · 种子 42</td><td>'+pct(row.old_knn)+'</td><td colspan="4">原始同版冻结记录，仅供参照</td></tr></table>'
 const actions=models[active].actions
 const fmt=x=>accuracy?sign(x*100)+' 个百分点':x.toFixed(4)
 const peak=arr=>arr.indexOf(Math.max(...arr))
 const pos=j=>'行 '+(Math.floor(j/5)-2)+'，列 '+(j%5-2)
 const max=k=>Math.max(1e-7,...Object.values(models).flatMap(m=>m.actions.flatMap(a=>a[k].map(Math.abs))))
 const scales={[top]:top==='weights'?1:max(top),[effect]:max(effect)}
 const unit=accuracy?'百分点':'NLL'
 $('attLegend').innerHTML='<span style="color:#b5f46b">■ '+(top==='weights'?'平均权重':'画面间波动')+' · %</span>　<span style="color:#ffad64">■ 替换后变差</span>　<span style="color:#65c6ff">■ 替换后改善</span> · '+unit+'　两模型共用色阶'
 function grid(a,k,i){
  return '<div class="attGrid">'+a[k].map((v,j)=>{
   const u=Math.sqrt(Math.min(1,Math.abs(v)/scales[k]))
   const rgb=k===top?'181,244,107':v<0?'101,198,255':'255,166,88'
   const val=k===top?(v*100).toFixed(1):(v*(accuracy?100:1)).toFixed(accuracy?1:2)
   return '<button data-cell="'+i+'-'+j+'" title="'+pos(j)+' · '+(k===top?pct(v):fmt(v))+'" style="background:rgba('+rgb+','+(.04+.92*u)+');color:'+(u>.59?'#071118':'#edf2f8')+'">'+(+val===0?'0':val)+'</button>'
  }).join('')+'</div>'
 }
 $('attCards').innerHTML=actions.map((a,i)=>'<article><h2>动作 '+ 'ABCD'[i]+'</h2><p>'+a.n+' 次 · 命中 '+pct(a.accuracy)+'</p><small>'+(top==='weights'?'平均注意力':'注意力标准差')+' (%)</small>'+grid(a,top,i)+'<small>'+(accuracy?'准确率下降 (百分点)':'负对数似然增加')+'</small>'+grid(a,effect,i)+'<p>最高权重格被替换后<br>'+fmt(a[effect][peak(a.weights)])+'</p></article>').join('')
 function inspect(i,j){
  $('attNote').textContent='动作 '+'ABCD'[i]+' · '+pos(j)+'　'+Object.entries(models).map(([k,m])=>{const a=m.actions[i];return names[k]+'　权重 '+pct(a.weights[j])+'　替换影响 '+fmt(a[effect][j])}).join('　｜　')
 }
 $('attCards').querySelectorAll('button').forEach(b=>b.onclick=()=>inspect(...b.dataset.cell.split('-').map(Number)))
 inspect(0,peak(actions[0].weights))
 exportRows=[['版本','测试区域','初始化','模型','动作','样本数','动作准确率','行偏移','列偏移','注意力','画面间标准差','均值遮挡准确率下降','均值遮挡损失增量','随机替换准确率下降','随机替换损失增量']]
 for(const [k,m] of Object.entries(models))m.actions.forEach((a,i)=>a.weights.forEach((v,j)=>exportRows.push([game,region,seed,k,'ABCD'[i],a.n,a.accuracy,Math.floor(j/5)-2,j%5-2,v,a.spread[j],a.drop[j],a.loss[j],a.swapDrop[j],a.swapLoss[j]])))
}
