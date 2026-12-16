const {items,spaces}=DATA.embedding
const tileIndex=new Map(items.map((r,i)=>[r.id,i]))
let focusTile=180,mode='texture'
const editionOf=r=>Object.keys(editions).filter(d=>r.areas.some(t=>t.startsWith(d+':')))
const groupColor=g=>'hsl('+((g*137.508)%360)+' 72% '+(g%2?73:58)+'%)'
const errorTotal=r=>r.errors[0]+r.errors[1]
function distances(z,i){
 return z.map(row=>Math.sqrt(row.reduce((s,v,j)=>s+(v-z[i][j])**2,0)))
}
function thumb(r){
 const el=document.createElement('canvas')
 el.width=el.height=16
 tiles(el.getContext('2d'),[r.id],1,16,0,0)
 return el
}
function tileSummary(r){
 const move=r.walk+r.stop?'能走 '+r.walk+' 次 · 受阻 '+r.stop+' 次 · 跨版误判 '+errorTotal(r)+' 次':'无进入尝试记录'
 return '#'+r.id+' '+editionOf(r).map(d=>editions[d]).join('/')+'　'+move
}
function pickTile(id){
 focusTile=id
 drawSpace()
}
function tileCard(r,distance){
 const b=document.createElement('button')
 b.title=tileSummary(r)
 b.append(thumb(r),'#'+r.id,document.createElement('br'))
 const v=document.createElement('span')
 v.textContent=distance==null?editionOf(r).map(d=>editions[d]).join('/'):distance.toFixed(1)
 v.className='hint';b.append(v)
 if(r.id===focusTile)b.classList.add('chosen')
 b.onclick=()=>pickTile(r.id)
 return b
}
function openEmbedding(){
 $('embed').innerHTML=`<section class="pad"><div class="row"><h2>图块特征空间</h2>
 <select id="spaceMode" aria-label="特征表示"><option value="texture">明暗纹理</option><option value="rgb">原始 RGB</option></select></div>
 <div class="row"><span class="hint">● 红版　◆ 火红版　白圈为选中图块</span>
 <select id="tint" aria-label="着色方式"><option value="groups">按簇着色</option><option value="errors">按跨版误判着色</option></select></div>
 <canvas id="scatter"></canvas><div id="hoverTile"></div><p id="spaceInfo"></p></section>
 <section class="pad"><div class="row"><h2>跨版本近邻</h2>
 <form id="lookup"><input type="number" id="tileNum" aria-label="图块编号" required min="0" step="1"> <button>查找</button></form></div>
 <div id="picked"></div><div id="near"></div>
 <p>图块下方为 32 维欧氏距离，越小越像。两种表示的距离尺度各自独立。悬停查看实测记录，点击切换查询。</p></section>
 <section class="pad" id="gallery"><div class="row"><h2 id="family"></h2>
 <select id="browse" aria-label="浏览簇"></select></div><div id="members"></div></section>`
 $('spaceMode').value=mode
 $('spaceMode').onchange=e=>{mode=e.target.value;drawSpace()}
 $('tint').onchange=drawSpace
 $('lookup').onsubmit=e=>{
  e.preventDefault()
  const id=Number($('tileNum').value)
  if(tileIndex.has(id))pickTile(id)
  else $('hoverTile').textContent='图块 #'+id+' 不在地图图集中。'
 }
 $('footer').textContent='按完整 RGB 去重，每种纹理只拟合一次。含两版训练与测试地图，仅用于事后探索，不参与预测训练。二维 t-SNE 用于浏览，簇和近邻在 32 维 PCA 空间计算。'
 drawSpace()
}
function drawSpace(){
 const i=tileIndex.get(focusTile),r=items[i]
 const space=spaces[mode],{xy,group}=space
 const g=group[i],k=Math.max(...group)+1
 const ds=distances(space.z,i)
 const order=items.map((_,n)=>n).sort((a,b)=>ds[a]-ds[b]||a-b)
 $('tileNum').value=r.id
 const locs=r.areas.map(a=>places[a.split(':')[1]])
 $('picked').replaceChildren(thumb(r))
 const details=document.createElement('div')
 details.innerHTML='<h2>#'+r.id+' · '+editionOf(r).map(d=>editions[d]).join('/')+' · 簇 '+g+'</h2><p>'+locs.join('、')+' · '+r.cells+' 格</p><p>'+(r.walk+r.stop?'实测能走 '+r.walk+' 次，受阻 '+r.stop+' 次':'没有目标格实测记录')+'</p>'
 if(r.walk+r.stop)details.innerHTML+='<p><span style="color:#ff7885">误判不能走 '+r.errors[0]+'</span>　<span style="color:#57ceff">误判能走 '+r.errors[1]+'</span></p>'
 if(r.example){
  const b=document.createElement('button');b.textContent='定位到误判格 ↗'
  b.onclick=()=>{
   const [d,area,id]=r.example
   init('compare');$('place').value=area;$('errorModel').value='2'
   $('falseBlock').checked=$('falsePass').checked=true
   selected[[d,area,2].join('-')]=id;drawCompare()
   $('inspect'+Object.keys(editions).indexOf(d)).scrollIntoView({block:'center'})
  }
  details.append(b)
 }
 $('picked').append(details)
 $('near').replaceChildren()
 for(const d of Object.keys(editions)){
  const h=document.createElement('h3');h.textContent=editions[d]+' · 最近 5 个图块'
  const grid=document.createElement('div');grid.className='neighbors'
  const closest=order.filter(n=>n!==i&&editionOf(items[n]).includes(d)).slice(0,5)
  grid.append(...closest.map(n=>tileCard(items[n],ds[n])))
  $('near').append(h,grid)
 }
 const highlight=n=>$('hoverTile').replaceChildren(thumb(items[n]),tileSummary(items[n])+' · 簇 '+group[n])
 highlight(i)
 const tint=$('tint').value==='errors'
 $('spaceInfo').textContent=items.length+' 种图块 · '+k+' 簇 · 轮廓系数 '+space.score.toFixed(3)+' · PCA 保留 '+pct(space.variance)+' 方差。'+
   (tint?'红色为误判不能走，蓝色为误判能走，紫色为两种都有。绿色为实测无误判，灰色为无记录。':'颜色表示聚类编号。点击散点或下方纹理查看对应的簇。')
 const [c,w,h]=canvas('scatter')
 const coords=xy.map(v=>v.slice())
 for(const dim of [0,1]){
  const a=xy.map(p=>p[dim]),min=Math.min(...a),span=Math.max(...a)-min||1
  coords.forEach(p=>p[dim]=20+(p[dim]-min)/span*((dim?h:w)-40))
 }
 function mark(n){
  const [x,y]=coords[n],q=items[n],rad=n===i?6:3.6
  const [b,p]=q.errors
  c.fillStyle=tint?(b&&p?'#ca96ff':b?'#ff566d':p?'#57ceff':q.walk+q.stop?'#b5f46b':'#435062'):groupColor(group[n])
  c.globalAlpha=group[n]===g||tint?1:.59
  c.beginPath()
  if(editionOf(q).includes('poke'))c.arc(x,y,rad,0,Math.PI*2)
  else {c.moveTo(x,y-rad-1);c.lineTo(x+rad+1,y);c.lineTo(x,y+rad+1);c.lineTo(x-rad-1,y);c.closePath()}
  c.fill();c.globalAlpha=1;c.strokeStyle='#0b1119';c.lineWidth=.8;c.stroke()
 }
 order.slice().reverse().forEach(mark)
 c.beginPath();c.arc(...coords[i],10,0,Math.PI*2);c.strokeStyle='white';c.lineWidth=2;c.stroke()
 function nearest(e){
  let best=-1,dist=14
  coords.forEach(([x,y],n)=>{const v=Math.hypot(x-e.offsetX,y-e.offsetY);if(v<dist){best=n;dist=v}})
  return best
 }
 $('scatter').onpointermove=e=>{const n=nearest(e);highlight(n<0?i:n)}
 $('scatter').onpointerleave=()=>highlight(i)
 $('scatter').onclick=e=>{const n=nearest(e);if(n>=0)pickTile(items[n].id)}
 options('browse',Array.from({length:k},(_,v)=>[v,'簇 '+v+' · '+group.filter(t=>t===v).length+' 种']))
 $('browse').value=g
 function list(){
  const id=+$('browse').value,subset=order.filter(n=>group[n]===id)
  $('family').textContent='簇 '+id+' · '+subset.length+' 种纹理，按与 #'+focusTile+' 的距离排序'
  $('members').replaceChildren(...subset.map(n=>tileCard(items[n],null)))
 }
 $('browse').onchange=list;list()
 exportRows=[['图块','版本与地点','簇','到 #'+focusTile+' 的距离','实测通过','实测受阻','误判不能走','误判能走'],
  ...order.map(n=>[items[n].id,items[n].areas.join(' '),group[n],ds[n].toFixed(5),items[n].walk,items[n].stop,...items[n].errors])]
}
