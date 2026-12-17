// Run pure scoring functions against the bundled recordings without opening a browser.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const html = fs.readFileSync('index.html','utf8')
const data = JSON.parse(html.split('const DATA=')[1].split(/;\r?\n/)[0])
const code = fs.readFileSync('spatial/viewer.js','utf8')
const score = new Function('list','keys','versions',
  code.slice(code.indexOf('const eq='),code.indexOf('const dot='))+
  code.slice(code.indexOf('function values'),code.indexOf('function table'))+
  'return summary(list)')
const ref = fs.readFileSync('out/versions/metrics.csv','utf8').trim().split(/\r?\n/).slice(1).map(s=>s.split(','))
const close = (a,b)=>assert.ok(Math.abs(a-b)<1e-6,a+' != '+b)
for(const domain of ['poke','firered']){
  const list=Object.values(data.sets[domain]).flatMap(s=>s.rows)
  const sums=score(list,['view','move','loc'],4)
  for(const [i,mode] of ['zero','online','transfer','context'].entries()){
    const row=ref.find(r=>r[0]===domain&&r[1]===mode)
    assert.equal(list.length,+row[2])
    ;[7,5,4].forEach((col,k)=>close(sums[k][i],+row[col]))
  }
}
for(const d of ['poke','firered']){
const pairs=Object.values(data.sets[d+'_paired']).flatMap(s=>s.rows)
const {frameAt,partnerAt}=new Function(code.slice(code.indexOf('function frameAt'),code.indexOf('function table'))+';return {frameAt,partnerAt}')()
for(const {rows} of Object.values(data.sets[d+'_paired'])){
 for(const [i,row] of rows.entries()){
  const j=partnerAt(rows,i)
  assert.notEqual(i,j)
  assert.equal(partnerAt(rows,j),i)
  assert.equal(rows[j].t,row.t)
  assert.equal(rows[j].a,row.a)
  assert.equal(frameAt(rows,i,true,row.t/30),i)
  assert.equal(rows[frameAt(rows,i,true,-1)].t,0)
  assert.equal(rows[frameAt(rows,i,true,2)].t,30)
 }
}
console.log('Checked paired timeline and switching for',pairs.length,'frames')
const rates=fs.readFileSync('out/versions/'+d+'/paired_accuracy.csv','utf8').trim().split(/\r?\n/).slice(1)
for(const line of rates){
  const [t,...v]=line.split(',').map(Number)
  score(pairs.filter(r=>r.t===t),['loc'],3)[0].forEach((x,i)=>close(x,v[i]))
}
}
assert.equal(data.old.length,30)
assert.doesNotMatch(html,/sokoban|推箱子/i)
const controls=fs.readFileSync('out/versions/motion_controls.csv','utf8').trim().split(/\r?\n/).slice(1)
for(const line of controls){
  const [domain,region,mode,n,blocked,acc,recall]=line.split(',')
  const regions=data.sets[domain]
  const rows=(+region===0?Object.values(regions):[regions[region]]).flatMap(m=>m.rows)
  const model=['zero','online','transfer','context'].indexOf(mode)
  const source=mode==='source_action_only'?(domain==='poke'?'firered':'poke'):domain
  const hit=r=>(model<0?data.priors[source][r.a]:r.motion[model])===r.actual
  const staticRows=rows.filter(r=>r.actual===4)
  assert.equal(rows.length,+n)
  assert.equal(staticRows.length,+blocked)
  close(rows.filter(hit).length/n,+acc)
  close(staticRows.filter(hit).length/blocked,+recall)
}
console.log('Verified',controls.length,'motion and blocked controls.')
const cellStats=new Function(code.slice(code.indexOf('function cellStats'),code.indexOf('const ink='))+';return cellStats')()
const errors=fs.readFileSync('out/versions/tile_errors.csv','utf8').trim().split(/\r?\n/).slice(1).map(line=>line.split(','))
for(const d of ['poke','firered'])for(const [region,m] of Object.entries(data.sets[d])){
  for(const [i,mode] of ['zero','online','transfer','context'].entries()){
    const {cells,outside,errors:bad}=cellStats(m,i)
    const sample=errors.filter(e=>e[0]===d&&e[1]===region&&e[2]===mode)
    assert.equal(sample.length,bad.reduce((n,c)=>n+c.errors.length,0)+outside.length)
    for(const e of sample){
      const index=m.rows.findIndex(r=>r.ep===+e[3]&&r.t===+e[4])
      const row=m.rows[index]
      assert.deepEqual(row.target,[+e[6],+e[7]])
      if(e[9]==='outside'){assert.ok(outside.includes(index));continue}
      const c=cells.get(+e[6]*m.w+ +e[7])
      assert.ok(c.errors.includes(index))
      assert.equal(c.tile,+e[8])
      assert.equal(c.tries,+e[10])
      assert.equal(c.errors.length,+e[11])
      assert.equal(c.kind===0?'false_block':'false_pass',e[9])
      if(c.kind===0)assert.deepEqual(row.target,row.pos)
      else assert.notDeepEqual(row.target,row.pos)
    }
  }
}
console.log('Checked',errors.length,'misclassification events across six maps and four modes.')
const {items,spaces}=data.embedding
assert.equal(new Set(items.map(r=>r.id)).size,items.length)
const emb=fs.readFileSync('spatial/embedding.js','utf8')
const distance=new Function(emb.slice(emb.indexOf('function distances'),emb.indexOf('function thumb'))+';return distances')()
for(const s of Object.values(spaces)){
  assert.equal(s.group.length,items.length)
  assert.equal(s.xy.length,items.length)
  assert.ok(s.z.every(z=>z.length===32&&z.every(Number.isFinite)))
  const i=items.findIndex(r=>r.id===180),dist=distance(s.z,i)
  assert.equal(dist[i],0)
  assert.ok(dist.every(Number.isFinite))
  for(const j of [0,100,200])assert.equal(dist[j],distance(s.z,j)[i])
}
for(const r of items){
  if(!r.example) continue
  const [d,area,id]=r.example
  assert.equal(data.sets[d][area].map[id],r.id)
}
assert.equal(items.reduce((a,r)=>a+r.errors[0]+r.errors[1],0),
  errors.filter(e=>e[2]==='transfer'&&e[9]!=='outside').length)
console.log('Validated embeddings and cross-version error links for',items.length,'tiles')
assert.equal(Object.keys(data.long).length,6)
for(const m of Object.values(data.long)){
 for(const [i,r] of m.records.entries()){
  const policy=i%2
  assert.equal(m.paths[policy].length,10001)
  assert.equal(m.first[policy].filter(t=>t<=r.step).length,r.covered)
  close(r.coverage,r.covered/m.total)
  assert.equal(Buffer.from(m.maps[policy][i>>1],'base64').length,Math.ceil(m.total/8))
 }
}
console.log('Verified six continuous exploration datasets')
const fx=data.effects
for(const policy of ['active','random'])for(const d of ['poke','firered']){
 const frames=fx[policy][d]
 assert.deepEqual(frames[0],{})
 for(const t of [100,1000,10000]){
  const rows=Object.values(frames[t])
  assert.ok(rows.reduce((s,r)=>s+r[1].flat().reduce((x,y)=>x+y,0),0)<=3*t)
  for(const [,a] of rows)assert.ok(a.length===4&&a.every(v=>v.length===9))
 }
 const f=frames[10000]
 const pairs=Object.keys(f).map(id=>[data.embedding.spaces.texture.group[data.embedding.items.findIndex(r=>r.id==id)],f[id][0]])
 const mixed=new Set(pairs.filter(([v,g])=>pairs.some(([w,h])=>v===w&&g!==h)).map(x=>x[0]))
 console.log(policy,d,pairs.length,'tiles, mixed texture clusters',mixed.size,'of',new Set(pairs.map(x=>x[0])).size)
}
const elements={}
const el=id=>elements[id]??={id,style:{},append(){},replaceChildren(...a){this.children=a},querySelectorAll(){return Object.values(elements)}}
for(const [k,v] of Object.entries({Domain:'firered',Space:'texture',Policy:'active',Step:'10000',Tile:''}))el('ef'+k).value=v
new Function('DATA','$','document','options','thumb','pct','colors',fs.readFileSync('spatial/embedding.js','utf8').split('function thumb')[0]+fs.readFileSync('spatial/effects.js','utf8')+';openEffects()')(data,el,{createElement:()=>({style:{},append(){}})},()=>{},()=>{},String,['blue','green'])
for(const d of ['poke','firered']){
 el('efDomain').value=d; el('efDomain').onchange()
 for(const t of [0,100,1000,10000]){
  el('efStep').value=t;el('efStep').onchange()
  el('efAll').children[0].onclick()
  assert.ok(el('efStats').textContent.includes('有效交互'))
 }
}
assert.equal(Object.keys(data.feedback).length,6)
for(const [key,m] of Object.entries(data.feedback)){
 assert.deepEqual(m.paths[0],data.long[key].paths[1])
 assert.deepEqual(m.maps[0],data.long[key].maps[1])
 assert.equal(m.paths[1].length,10001)
}
const ctx=new Proxy({},{get:()=>()=>{}})
new Function('DATA','$','canvas','options','tiles','pct','editions','places','tab','let exportRows;'+fs.readFileSync('spatial/longrun.js','utf8')+';openLong()')(data,el,()=>[ctx,500,240],()=>{},()=>{},x=>(100*x).toFixed(2),{},[],'feedback')
assert.match(el('coverageNumbers').innerHTML,/54.08/)
assert.match(el('unseenNumbers').innerHTML,/80.56/)
el('longSeek').value=0
el('longSeek').oninput()
assert.match(el('unseenNumbers').innerHTML,/—/)
assert.equal(data.seeds.seeds.length,10)
assert.equal(Object.keys(data.seeds.maps).length,6)
const initSeed=new Function('DATA','$','canvas','options','pct','editions','places','let exportRows;'+fs.readFileSync('spatial/seeds.js','utf8')+';openSeeds();return ()=>exportRows')
el('seedMetric').value=1
el('seedRange').value=data.seeds.steps.indexOf(1000)
const readSeed=initSeed(data,el,()=>[ctx,600,250],id=>{el(id).value='all'},x=>(100*x).toFixed(2),{},[])
assert.match(el('seedValue0').innerHTML,/47.01/)
assert.match(el('seedValue0').innerHTML,/\+1.71/)
const reference=fs.readFileSync('results/paired.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
for(const map of ['all',...Object.keys(data.seeds.maps)])for(const metric of [1,2]){
 el('seedMap').value=map
 el('seedMetric').value=metric
 el('seedDiff').checked=metric===2
 el('seedRange').value=data.seeds.steps.length-1
 el('seedRange').oninput()
 const ref=reference.filter(r=>r[0]===map&&r[2]!==(['','accuracy','matched'][metric]))
 readSeed().slice(1).sort((a,b)=>a[1]-b[1]).forEach((row,i)=>row.slice(3).forEach((v,j)=>close(+ref[i][j+3],v)))
}
console.log('Verified paired confidence intervals and seed counts on all maps')
new Function(html.split('<script>')[1].split('</script>')[0])

const scoreWorld=new Function(fs.readFileSync('spatial/world.js','utf8')+';return worldScore')()
for(const [d,n,size,covered] of [['firered',309,219659,32626],['poke',29,15916,1643]]){
 const {regions,runs}=data.world[d]
 assert.equal(regions.length,n)
 assert.equal(regions.reduce((a,r)=>a+r.grid.length,0),size)
 for(const region of regions){
  assert.equal(region.grid.length,region.truth.length)
  assert.equal(region.grid.length%region.w,0)
 }
 for(const [name,steps] of Object.entries(runs)){
  let prev=0
  for(const [t,memory] of Object.entries(steps)){
   const count=regions.reduce((s,r)=>s+scoreWorld(r,memory).seen,0)
   assert.ok(count>=prev&&count<=size)
   if(t==10000&&name==='ViridianCity')assert.equal(count,covered)
   prev=count
  }
 }
}
console.log('Verified world coverage on all 338 layouts')
const worldCode=fs.readFileSync('spatial/world.js','utf8')
const {worldCompare,worldNumbers}=new Function(worldCode+';return {worldCompare,worldNumbers}')()
const worldRef=fs.readFileSync('results/world_comparison.csv','utf8').trim().split(/\r?\n/).slice(1)
let checked=0
for(const [domain,world] of Object.entries(data.world))for(const [name,steps] of Object.entries(world.runs)){
 for(const t of Object.keys(steps))for(const [j,limit] of world.limits.entries()){
  const groups=worldCompare(world,name,t,j+1)
  for(const scope of ['all','other'])groups.forEach((g,i)=>{
   const [d,s,step,l,sc,method,...vals]=worldRef[checked++].split(',')
   assert.deepEqual([d,s,step,+l,sc,method],[domain,name,t,limit,scope,['exact','visual','context'][i]])
   const actual=worldNumbers(scope==='all'?g:g.filter(r=>r.region.name!==name))
   actual.forEach((n,k)=>n==null?assert.equal(vals[k],''):close(+vals[k],n))
  })
 }
}
assert.equal(checked,worldRef.length)
console.log('Verified all',checked,'world comparison rows')
const worldControls={}
function control(id){
 return worldControls[id]??={value:'',style:{},getContext:()=>ctx,replaceChildren(...kids){this.children=kids}}
}
for(const [k,v] of Object.entries({wd:'firered',wlimit:2,wmethod:2}))control(k).value=v
const exportWorld=new Function('DATA','$','document','options','pct','let exportRows;'+worldCode+';openWorld();return ()=>exportRows')(data,control,{createElement:()=>({style:{},setAttribute(){},classList:{toggle(){}}})},()=>{},x=>(100*x).toFixed(2))
assert.match(control('wm').innerHTML,/33.31/)
control('wmethod').value=1;control('wmethod').onchange()
control('wgrid').children[4].onclick()
control('wadded').checked=true;control('wadded').onchange()
control('wd').value='poke';control('wd').onchange()
control('wlimit').value=1;control('wlimit').onchange()
assert.equal(exportWorld().length,1+6+29*3)

const attCode=fs.readFileSync('spatial/attention.js','utf8')
const attSummary=new Function(attCode+';return summarizeAttention')()
for(const [domain,runs] of Object.entries(data.attention)){
 assert.equal(Object.keys(runs).length,5)
 for(const [seed,run] of Object.entries(runs)){
  assert.equal(run.rows.length,4)
  for(const [i,row] of run.rows.entries()){
   const recorded=Object.values(data.sets[domain]).filter((_,j)=>i===0||i===j+1).flatMap(s=>s.rows)
   assert.equal(row.count,recorded.length)
   close(row.old_knn,recorded.filter(r=>r.motion[0]===r.actual).length/row.count)
   for(const key of ['fixed','scene']){
    assert.equal(run.curves[key].length,30)
    const m=row[key]
    close(m.accuracy,m.actions.reduce((n,r)=>n+r.accuracy*r.n,0)/row.count)
    for(const a of m.actions){
     assert.ok(Math.abs(a.weights.reduce((s,x)=>s+x,0)-1)<.00001)
     for(const k of ['weights','spread','loss','drop','swapDrop','swapLoss']){
      assert.equal(a[k].length,25)
      assert.ok(a[k].every(Number.isFinite))
     }
    }
   }
  }
 }
 const actions=attSummary(Object.values(runs),0,'scene').actions
 assert.deepEqual(actions.map(a=>a.weights.indexOf(Math.max(...a.weights))),[13,11,17,7])
}
const inputs={}
const aid=id=>inputs[id]??={value:'',querySelectorAll:()=>[]}
for(const [k,v] of Object.entries({Game:'poke',Region:'0',Seed:'all',Model:'scene',Weights:'weights',Mask:'swap',Metric:'Drop'}))aid('att'+k).value=v
const attExport=new Function('DATA','$','options','pct','places','let exportRows;'+attCode+';openAttention();return ()=>exportRows')(data,aid,()=>{},x=>(100*x).toFixed(2),[])
assert.match(aid('attScores').innerHTML,/84.22/)
for(const game of ['poke','firered'])for(const key of ['fixed','scene'])for(const mask of ['mean','swap'])for(const metric of ['Drop','Loss']){
 aid('attGame').value=game;aid('attModel').value=key;aid('attMask').value=mask;aid('attMetric').value=metric
 aid('attGame').onchange()
 assert.equal((aid('attCards').innerHTML.match(/data-cell/g)||[]).length,200)
 assert.equal(attExport().length,201)
 assert.doesNotMatch(aid('attCards').innerHTML,/undefined|NaN/)
}
console.log('Verified paired attention, original KNN, and all occlusion heatmaps')
const navJs=fs.readFileSync('spatial/navigation.js','utf8')
const navLib=new Function(navJs+';return {navBoard,navView}')()
for(const [key,route] of Object.entries(data.navigation)){
 const [domain,id]=key.split('_'),b=navLib.navBoard(data.sets[domain],id)
 const counts=new Map()
 const viewKey=p=>navLib.navView(b,p).join(',')
 for(let y=0;y<b.h;y++)for(let x=0;x<b.w;x++){
  const k=viewKey([y,x]);counts.set(k,(counts.get(k)||0)+1)
 }
 for(const run of Object.values(route.runs)){
  assert.equal(run.trace.length,run.steps+1)
  assert.equal(run.trace.filter(f=>f.collision).length,run.collisions)
  for(const f of run.trace){
   assert.equal(viewKey(f.actual),viewKey(f.estimate))
   assert.equal(f.matches,counts.get(viewKey(f.actual)))
  }
 }
}
const navNodes={}
const navEl=id=>navNodes[id]??={value:''}
navEl('navGame').value='poke';navEl('navSeed').value='42';navEl('navRoute').value='0'
const navRows=new Function('DATA','$','canvas','tiles','options','eq','pct','let timer,exportRows;'+navJs+';openNavigation();return ()=>exportRows')(data,navEl,()=>[ctx,400,500],()=>{},()=>{},(a,b)=>a.join()===b.join(),String)
assert.match(navEl('navState').innerHTML,/到达终点/)
navEl('navStart').onclick();navEl('navHit').onclick()
assert.match(navEl('navState').innerHTML,/碰撞 1 次/)
navEl('navGame').value='firered';navEl('navGame').onchange()
assert.equal(navRows().length,259)
console.log('Verified visual matches, navigation controls and collision replay')
const coverageLib=new Function(navJs+';return navCoverage')()
for(const [key,route] of Object.entries(data.navigation)){
 const [d,id]=key.split('_'),board=navLib.navBoard(data.sets[d],id)
 for(const [seed,run] of Object.entries(route.runs)){
  const {frames,first,total}=coverageLib(board,run.trace)
  assert.equal(total,+id?board.w*board.h:d==='poke'?3600:4800)
  for(const i of [0,1,run.steps,Math.floor(run.steps/2),0]){
   assert.equal(frames[i].seen,first.filter(t=>t>=0&&t<=i).length)
   assert.ok(frames[i].seen>=frames[i].walked)
  }
  run.trace.forEach((r,i)=>{if(r.collision)assert.deepEqual(frames[i],frames[i-1])})
  if(+id===0&&seed==='42')assert.deepEqual(frames.at(-1),d==='poke'?{seen:817,walked:178}:{seen:900,walked:189})
 }
}
navEl('navFog').checked=true
navEl('navStart').onclick()
assert.match(navEl('navCoverage').innerHTML,/15 \/ 4800/)
navEl('navEnd').onclick()
assert.match(navEl('navCoverage').innerHTML,/900 \/ 4800/)
assert.equal(navRows().at(-1).at(-2),900/4800)
console.log('Verified 40 coverage timelines, rewind and CSV')
for(const m of Object.values(data.training)){
 assert.equal(m.frames.length,2001)
 assert.equal(m.frames.at(-1)[1],67)
 const seen=new Set(),visited=new Set()
 for(const [t,[pos,ep,a,start,hits,v,tries,feet]] of m.frames.entries()){
  for(const p of start===null?[pos]:[start,pos]){
   visited.add(p)
   const y=Math.floor(p/m.w),x=p%m.w
   for(let r=Math.max(0,y-2);r<=Math.min(m.h-1,y+2);r++)
    for(let c=Math.max(0,x-2);c<=Math.min(m.w-1,x+2);c++)seen.add(r*m.w+c)
  }
  assert.equal(v,seen.size)
  assert.equal(feet,visited.size)
  assert.equal(tries,m.first[1].filter(n=>n<=t).length)
 }
}
const trJs=fs.readFileSync('spatial/training.js','utf8')
const trExport=new Function('DATA','$','canvas','tiles','drawAgent','pct','editions','let timer,exportRows;'+trJs+';openTraining();return ()=>exportRows')(data,navEl,()=>[ctx,480,400],()=>{},()=>{},String,{},)
navEl('trReset').onclick()
assert.equal(navEl('trSeek').value,31)
navEl('trLast').onclick()
assert.match(navEl('trCountpoke').innerHTML,/1097/)
assert.equal(trExport().length,4003)
console.log('Verified training replay across both maps and all resets')
const genCode=fs.readFileSync('spatial/generalization.js','utf8')
const {genDecode,genLayout}=new Function(genCode+';return {genDecode,genLayout}')()
const g=data.general
const csvGen=fs.readFileSync('results/generalization.csv','utf8').trim().split(/\r?\n/).slice(1)
assert.equal(csvGen.length,384)
for(const target of ['poke','firered']){
 const regions=data.world[target].regions
 const layout=genLayout(regions,target==='poke'?g.zones:null)
 const truth=regions.map(r=>r.truth).join('')
 assert.equal(layout.total,truth.length)
 const sourceBox=layout.boxes[g.maps[target].source]
 assert.equal(regions[sourceBox.i].name,'PewterCity')
 for(const r of regions)for(const tile of r.grid)if(tile>=0)assert.ok(Number.isInteger(g.maps[target].atlas[tile]))
 for(const source of ['poke','firered'])for(const [j,t] of g.steps.entries())for(const [k,method] of g.methods.entries()){
  const record=g.runs[source+'_'+target][j][k],z=genDecode(record,truth.length)
  let seen=0,correct=0,held=0,hit=0,falsePass=0
  for(let i=0;i<z.length;i++){
   if(!z[i])continue
   const ok=(z[i]===1)===(truth[i]==='1')
   seen++;correct+=+ok;falsePass+=+(z[i]===1&&!ok)
   const idx=i-sourceBox.start
   if(source!==target||idx<0||idx>=sourceBox.w*sourceBox.h||data.training[target].first[1][idx]>t){held++;hit+=+ok}
  }
  assert.deepEqual(record.slice(0,5),[seen,seen?correct/seen:null,held,held?hit/held:null,falsePass])
  if(!t)assert.equal(seen,0)
  const row=csvGen.find(x=>x.startsWith([source,target,t,method,''].join(','))).split(',')
  assert.equal(+row[5],source===target?data.training[source].frames[t][6]:0)
  close(+row[11],seen/truth.length)
 }
}
const ge={}
function ged(id){return ge[id]??={id,value:''}}
ged('genTarget').value='poke';ged('genSeek').value='11';ged('genLayer').value='prediction'
const genRows=new Function('DATA','$','canvas','tiles','document','options','editions','pct','let timer,exportRows;'+genCode+';openGeneral();return ()=>exportRows')(data,ged,()=>[ctx,500,400],()=>{},{createElement:()=>({getContext:()=>ctx})},()=>{},{poke:'红版',firered:'火红版'},x=>(100*x).toFixed(2))
assert.equal(genRows().length,385)
assert.match(ged('gw0').innerHTML,/动作 D/)
assert.equal(ged('gw0').innerHTML.match(/<span/g).length,100)
ged('genModel').value='2';ged('genModel').onchange()
assert.match(ged('gl1').textContent,/416 .*1 种图块/)
ged('genTarget').value='firered';ged('genTarget').onchange()
assert.match(ged('gl1').textContent,/4497 .*51 种图块/)
ged('genSeek').value='0';ged('genSeek').oninput()
assert.match(ged('gs1').innerHTML,/上色准确率 —/)
ged('genArea').value='1';ged('genArea').onchange()
console.log('Verified 384 overlays, held-out accuracy and transfer controls')

const probes=JSON.parse(fs.readFileSync('results/entry/probes.json','utf8'))
assert.deepEqual(data.probes,probes)
for(const [game,pro] of Object.entries(probes)){
 let measured=0,complete=0,errors=0
 for(const row of pro.rows){
  const [r,y,x,v,e,g]=row,m=data.sets[game][r]
  assert.ok(y>0&&x>0&&y<m.h-1&&x<m.w-1)
  const bits=row.slice(10,14)
  assert.equal(g,bits.includes(-1)?-1:parseInt(bits.join(''),2))
  if(g>=0)complete++
  if(bits.every(b=>b<0))assert.equal(row[14],-1)
  else assert.ok(bits.every(b=>b<0||15*b===row[14]))
  measured+=bits.filter(b=>b>=0).length
  errors+=+bits.some((b,i)=>b>=0&&+(row[6+i]>=.5)!==b)
 }
 assert.deepEqual([measured,complete,errors],game==='poke'?[6851,825,247]:[8903,1228,513])
}
console.log('Verified three-cluster probe records and missing directions')
