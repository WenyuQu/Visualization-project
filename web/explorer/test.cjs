// Renderer and interaction tests. No browser or network required.
// Requires Node 20+ and @napi-rs/canvas.
const {createCanvas}=require('@napi-rs/canvas');
const fs=require('node:fs'),assert=require('node:assert/strict');
const html=fs.readFileSync('explorer.html','utf8');
const mock=()=>({style:{setProperty(){}},dataset:{},setAttribute(){},classList:{toggle(){}},querySelector(){return null},insertAdjacentHTML(){},click(){if(!this.disabled)this.onclick?.()},remove(){},previousElementSibling:{querySelector:()=>({})}});
const dom={},groups={};
for(const id of html.matchAll(/id="([\w-]+)"/g))dom['#'+id[1]]=mock();
for(const [key,count] of [['#views .seg button',4],['#mode button',2],['.ends span',3]])groups[key]=Array.from({length:count},mock);
for(const id of ['main','#inspect .close','#dataset button','#guide button','#clock b'])dom[id]=mock();
dom['#dataset'].querySelector=dom['#guide'].querySelector=mock;
dom['#encoded'].textContent=html.match(/octet-stream">([^<]+)/)[1];
dom['#color'].selectedIndex=0;dom['#speed'].value='.025';
for(const field of html.matchAll(/<input [^>]+>/g)){
 const attrs=Object.fromEntries([...field[0].matchAll(/(\w+)="([^"]+)"/g)].map(([,k,v])=>[k,v]));
 Object.assign(dom['#'+attrs.id],attrs,{defaultValue:attrs.value});
}
groups['aside input']=['#brightness','#tails','#filter'].map(s=>dom[s]);
groups['footer button,footer input,footer select']=['#play','#prev','#next','#time','#speed','#loop'].map(s=>dom[s]);
groups['aside input,#color']=[...groups['aside input'],dom['#color']];
for(const key of ['#plot','#overlay']){
 const c=dom[key]=createCanvas(1,1);c.clientWidth=1000;c.clientHeight=700;c.setPointerCapture=()=>{};
}
const document={querySelector:s=>dom[s],querySelectorAll:s=>groups[s]||[]};
const window={addEventListener(){}},matchMedia=()=>({matches:false}),ResizeObserver=class{observe(){}},devicePixelRatio=1,requestAnimationFrame=()=>{};
const mainJS=html.split('<script>')[1].split('</script>')[0];
function check(){
 assert.throws(()=>decode(''),/Unsupported dataset/);
 assert.throws(()=>decode(btoa('LUM1xxxx')),/Wrong dataset size/);
 assert.equal(tracks.length,58188);
 assert.equal(pos.length/3,1235435);
 assert.ok([...pos.slice(0,3)].every((v,i)=>Math.abs(v-[-3.221074,-4.9414015,7.46794-9.5][i])<.00026));
 assert.equal(tracks[0].b,90);
 function sample(file){
  const c=createCanvas(W,H),g=c.getContext('2d');g.fillStyle='#070c14';g.fillRect(0,0,W,H);
  g.drawImage(plot,0,0);g.drawImage(overlay,0,0);
  if(process.argv[2])fs.writeFileSync(process.argv[2]+'/'+file+'.png',c.toBuffer('image/png'));
 }
 sample('volume');
 console.log('active:',document.querySelector('#activity').textContent);
 const t0=performance.now();
 for(let i=0;i<6;i++){now+=.5;draw()}
 console.log('flow ms per frame:',(performance.now()-t0)/6);
 $('#play').click();assert.equal(playing,false);
 $('#prev').click();assert.equal(now,149);$('#next').click();assert.equal(now,151);
 seek(50);draw();
 const [x,y]=point(tracks[0],50);
 pick(x,y);assert.equal(selected,0);$('#replay').click();assert.equal(now,0);
 for(let j=0;j<32;j++)tick(last+120);
 assert.equal(now,90);assert(!playing);
 $('#inspect .close').click();assert.equal(selected,-1);
 all('#mode button')[1].click();assert(!flow);assert($('#play').disabled);
 view(1);draw();sample('front');pick(...point(tracks[0],10).slice(0,2));assert(selected>=0);
 const prevX=px[0];view(2);draw();assert.notEqual(px[0],prevX);
 $('#zin').click();assert(zoom>1);$('#home').click();assert.equal(zoom,1);
 $('#filter').value=40;settings();assert(minSpeed===40);assert($('#count').textContent!=='58,188');
 for(const v of [1,2]){$('#color').selectedIndex=v;settings();draw();assert.equal(colour,v)}
 $('#reset').click();assert(flow&&playing&&minSpeed===0&&now===148);
 $('#loop').click();now=397;tick(last+100);assert.equal(now,398);assert(!playing);
 $('#loop').click();$('#play').click();tick(last+100);assert.equal(now,2.5);
 plot.clientWidth=390;plot.clientHeight=610;resize();draw();sample('small');
 console.log('All renderer and control checks passed.');
}
assert(mainJS.trimEnd().endsWith('}'));
eval(mainJS.trimEnd().slice(0,-1)+'\n('+check.toString()+')();}');
