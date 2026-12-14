'use strict';
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const paths={
 db:'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0 M4 6v12a8 3 0 0 0 16 0V6 M4 12a8 3 0 0 0 16 0',
 help:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0 M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2 M12 17h.01',
 full:'M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5',
 adjust:'M3 7h4m4 0h10M3 17h10m4 0h4 M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
 home:'M3 5v6h6 M3 11a9 9 0 1 1 2 7',spin:'M20 9c-2-4-17-4-18 3s20 7 20 0 M20 4v5h-5 M12 3v18',
 plus:'M5 12h14 M12 5v14',minus:'M5 12h14', x:'M6 6l12 12 M18 6L6 18',
 closePanel:'M3 4h18v16H3z M14 4v16 M7 9l3 3-3 3',
 flow:'M2 12h5l3-8 4 16 3-8h5',path:'M5 17Q3 10 10 10t9-5 M5 17a2 2 0 1 0 .01 0 M19 1a2 2 0 1 0 .01 0',
 play:'M6 4L20 12 6 20Z',pause:'M6 5h4v14H6z M14 5h4v14h-4z',
 prev:'M5 5v14 M19 5L8 12l11 7Z',next:'M19 5v14 M5 5l11 7-11 7Z',
 loop:'M3 11V9a3 3 0 0 1 3-3h14l-3-3 M20 6l-3 3 M21 13v2a3 3 0 0 1-3 3H4l3 3 M4 18l3-3'
};
function icon(el,key){el.querySelector('svg')?.remove();el.insertAdjacentHTML('afterbegin','<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[key]+'"/></svg>')}
all('[data-i]').forEach(el=>icon(el,el.dataset.i));
const clamp=(v,l,h)=>Math.max(l,Math.min(h,v)), pressed=(el,v)=>el.setAttribute('aria-pressed',v);
const plot=$('#plot'),ctx=plot.getContext('2d'),overlay=$('#overlay'),hud=overlay.getContext('2d');
const fmt=n=>n.toLocaleString('en-US'), end=398;
let now=148,playing=!matchMedia('(prefers-reduced-motion: reduce)').matches,loop=true,spin=false,flow=true,selected=-1,replay=false,dirty=true,paint=true;
let yaw=.36,pitch=-.18,zoom=1,panX=0,panY=0,W,H,dpr,scale,cx,cy,ax,ay,bx,by,bz;
let minSpeed=0,colour=0,opacity=.4,tail=12;
const maps=[[[68,103,252],[15,193,252],[70,244,205],[255,215,111],[255,96,68]],[[131,97,254],[56,188,255],[121,248,210]],[[54,184,255],[255,109,83]]];
const legends=[['0','25','50+ mm/s'],['4','9.5','15 mm'],['−Z','','+Z']];
const rgb=c=>'rgb('+c.join(',')+')';
function palette(stops){
 return Array.from({length:64},(_,i)=>{
  let k=i/63*(stops.length-1),j=Math.min(stops.length-2,Math.floor(k));
  return stops[j].map((v,a)=>Math.round(v+(stops[j+1][a]-v)*(k-j)));
 });
}
let lut=palette(maps[0]);
function decode(encoded){
 const s=atob(encoded);
 if(s.slice(0,4)!=='LUM1')throw Error('Unsupported dataset');
 const buf=Uint8Array.from(s,c=>c.charCodeAt(0)).buffer;
 const n=new DataView(buf).getUint32(4,true),raw=new Int16Array(buf),bytes=new Uint8Array(buf);
 if(n!==58188||buf.byteLength!==7645370)throw Error('Wrong dataset size');
 const pos=new Float32Array((raw.length-4-2*n)),tracks=[];
 let off=4,k=0;
 for(let id=0;id<n;id++){
  const a=bytes[off*2],b=bytes[off*2+1],speed=(raw[off+1]&65535)*.01;
  if(a>=b||b>199||off+2+3*(b-a+1)>raw.length)throw Error('Invalid time range');
  off+=2;const start=k;
  for(let j=a;j<=b;j++){
   pos[k++]=raw[off++]/2000;pos[k++]=raw[off++]/2000;pos[k++]=raw[off++]/2000-9.5;
  }
  tracks.push({a:a*2,b:b*2,speed,start,last:k-3,dir:pos[k-1]-pos[start+2]>=0?63:0});
 }
 if(off!==raw.length||k!==pos.length)throw Error('Incomplete dataset');
 return {pos,tracks};
}
function loadData(){
 const el=$('#encoded');
 try{return decode(el.textContent)}
 catch(error){
  $('#activity').textContent='Data unavailable';
  $('#problem').hidden=false;
  return null;
 }finally{el.remove()}
}
const data=loadData();
if(data){
const {pos,tracks}=data,px=new Float32Array(pos.length/3),py=new Float32Array(px.length);
const colourIndex=(tr,z)=>colour===0?tr.col:colour===1?clamp(Math.round((z+5.5)*63/11),0,63):tr.dir;
for(const tr of tracks)tr.col=Math.min(63,Math.round(tr.speed*63/50));
function resize(){
 W=plot.clientWidth;H=plot.clientHeight;
 if(!W||!H)return;
 dpr=Math.min(devicePixelRatio||1,2,Math.sqrt(3100000/(W*H)));
 for(const c of [plot,overlay]){c.width=Math.round(W*dpr);c.height=Math.round(H*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);hud.setTransform(dpr,0,0,dpr,0,0);
 dirty=true;
}
const observer=new ResizeObserver(resize);observer.observe(plot);
function project(){
 const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch);
 scale=Math.min(W/14.2,H/15.1)*zoom;
 cx=W*.5+panX;cy=H*.495+panY;
 ax=c*scale;ay=s*scale;bx=-s*v*scale;by=c*v*scale;bz=u*scale;
 for(let j=0,k=0;j<px.length;j++,k+=3){
  px[j]=cx+ax*pos[k]+ay*pos[k+1];py[j]=cy+bx*pos[k]+by*pos[k+1]+bz*pos[k+2];
 }
 const mm=[.05,.1,.2,.5,1,2,5,10].find(m=>m*scale>=37)||10;
 $('#scaleText').textContent=mm+' mm';$('#scaleBar').style.width=mm*scale+'px';
}
// Integrate subpixel samples into an additive, tone-mapped reference volume.
// Cache the projection separately from the animated overlay for steady playback.
let referenceImage,frame;
function reference(){
 dirty=false;paint=true;project();
 const w=plot.width,h=plot.height;
 if(!frame||frame.width!==w||frame.height!==h){
  frame=ctx.createImageData(w,h);referenceImage=ctx.createImageData(w,h);
 }
 const pix=referenceImage.data;
 new Uint32Array(pix.buffer).fill(0xff0d0805);
 if(opacity===0)return;
 const intensity=(flow?opacity:opacity*2.1)*.17;
 const gain=clamp((scale/50)**1.45,.24,2.5)*dpr**1.5*intensity;
 const step=spin||dragging?3:1;
 for(const tr of tracks){
  if(tr.speed<minSpeed)continue;
  const start=tr.start/3,last=tr.last/3;
  for(let i=start;i<last;i+=step){
   const to=Math.min(last,i+step),x=px[i]*dpr,y=py[i]*dpr,dx=px[to]*dpr-x,dy=py[to]*dpr-y;
   const n=step>1?1:Math.max(1,Math.ceil(Math.max(Math.abs(dx),Math.abs(dy))*.8));
   const col=lut[colourIndex(tr,pos[i*3+2])],weight=gain*(to-i)/n*(.48+Math.min(1,tr.speed/32));
   for(let p=0;p<n;p++){
    const X=x+dx*p/n,Y=y+dy*p/n;
    if(X<0||X>=w-1||Y<0||Y>=h-1)continue;
    const ix=X|0,iy=Y|0,fx=X-ix,fy=Y-iy,k=(iy*w+ix)*4;
    for(let j=0;j<4;j++){
     const a=k+(j&1)*4+(j>>1)*w*4,f=weight*(j&1?fx:1-fx)*(j&2?fy:1-fy);
     const fade=Math.min(.98,f)*(1-Math.max(pix[a],pix[a+1],pix[a+2])/258);
     pix[a]+=col[0]*fade;pix[a+1]+=col[1]*fade;pix[a+2]+=col[2]*fade;pix[a+3]=255;
    }
   }
  }
 }

}
function point(tr,t){
 const f=clamp((t-tr.a)*.5,0,(tr.last-tr.start)/3),i=tr.start/3+Math.floor(f),j=Math.min(tr.last/3,i+1),r=f%1;
 return [px[i]+(px[j]-px[i])*r,py[i]+(py[j]-py[i])*r,i,j,r];
}
function axes(){
 if(H<300||W<310)return;
 const x=W-50,y=H-51,len=23/scale;
 hud.font='12px system-ui';hud.textAlign='center';hud.textBaseline='middle';hud.lineWidth=1.5;
 for(const [dx,dy,color,name] of [[ax,bx,'#f3908b','X'],[ay,by,'#62e6c0','Y'],[0,bz,'#7cafff','Z']]){
  const a=dx*len,b=dy*len;if(Math.hypot(a,b)<4)continue;
  hud.strokeStyle=hud.fillStyle=color;hud.beginPath();hud.moveTo(x,y);hud.lineTo(x+a,y+b);hud.stroke();
  hud.fillText(name,x+a*1.43,y+b*1.43);
 }
 hud.fillStyle='#d5e1ea';hud.beginPath();hud.arc(x,y,2.8,0,Math.PI*2);hud.fill();
}
function draw(){
 if(dirty)reference();paint=false;hud.clearRect(0,0,W,H);
 let count=0;
 if(flow){
  const w=frame.width,h=frame.height,pix=frame.data;
  pix.set(referenceImage.data);
  const radius=clamp(.46+scale/85,.65,3)*dpr;
  for(const tr of tracks){
   if(tr.speed<minSpeed||tr.a>now||tr.b<now)continue;
   count++;
   const [x,y,i,j,r]=point(tr,now);
   let xx=x*dpr,yy=y*dpr;
   const col=lut[colourIndex(tr,pos[3*i+2])];
   // Sample along each trail in screen space, attenuating with data age.
   for(let k=i;tail&&k>=tr.start/3;k--){
    const age=(i-k+r)*2,prevAge=Math.max(0,age-2);
    if(prevAge>=tail)break;
    const dx=px[k]*dpr-xx,dy=py[k]*dpr-yy;
    const n=Math.ceil(Math.max(Math.abs(dx),Math.abs(dy)));
    if(n>0&&Math.min(xx,xx+dx)<w&&Math.max(xx,xx+dx)>0&&Math.min(yy,yy+dy)<h&&Math.max(yy,yy+dy)>0){
     for(let u=0;u<n;u++){
      const f=u/n,v=(prevAge+(age-prevAge)*f)/tail;if(v>1)break;
      const X=xx+dx*f,Y=yy+dy*f;
      if(X<0||X>=w-1||Y<0||Y>=h-1)continue;
      const ix=X|0,iy=Y|0,fx=X-ix,fy=Y-iy,idx=(iy*w+ix)*4;
      const strength=(1-v)*.63*radius;
      for(let q=0;q<4;q++){
       const a=idx+(q&1)*4+(q>>1)*w*4,g=strength*(q&1?fx:1-fx)*(q&2?fy:1-fy);
       pix[a]+=col[0]*g;pix[a+1]+=col[1]*g;pix[a+2]+=col[2]*g;
      }
     }
    }
    xx+=dx;yy+=dy;
   }
   const X=x*dpr,Y=y*dpr,R=radius*2.25;
   for(let v=Math.max(0,Math.ceil(Y-R));v<=Y+R&&v<h;v++){
    for(let u=Math.max(0,Math.ceil(X-R));u<=X+R&&u<w;u++){
     const d=((u-X)**2+(v-Y)**2)/(radius*radius);
     if(d>5)continue;
     const a=(v*w+u)*4,g=1.45/(1+2.4*d+d*d);
     pix[a]+=col[0]*g;pix[a+1]+=col[1]*g;pix[a+2]+=col[2]*g;
    }
   }
  }
 }
 ctx.putImageData(flow?frame:referenceImage,0,0);
 $('#activity').textContent=flow?fmt(count)+' active':'All timestamps';
 if(selected>=0){
  const tr=tracks[selected],[x,y,i,j,r]=point(tr,now);
  hud.strokeStyle='#fff';hud.lineWidth=2.4;hud.beginPath();
  for(let k=tr.start/3;k<=tr.last/3;k++)hud.lineTo(px[k],py[k]);
  hud.stroke();hud.lineWidth=1.5;hud.beginPath();hud.arc(x,y,8,0,2*Math.PI);hud.stroke();
  const xyz=[0,1,2].map(a=>(pos[i*3+a]*(1-r)+pos[j*3+a]*r+(a===2?9.5:0)).toFixed(2));
  $('#details').innerHTML='Mean speed &nbsp; '+tr.speed.toFixed(2)+' mm/s<br>Interval &nbsp; '+tr.a+'–'+tr.b+' ms<br>XYZ &nbsp; '+xyz.join(', ')+' mm'+(now<tr.a||now>tr.b?'<br>Nearest endpoint':'');
 }
 axes();
 $('#time').value=now;fill($('#time'));$('#clock b').textContent=now.toFixed(1);
}
function select(id){
 selected=id;replay=false;paint=true;$('#inspect').hidden=id<0;
 if(id<0)return;
 $('#trackName').textContent='Track #'+(id+1);setPlay(false);
}
function pick(x,y){
 let best=flow?16*16:10*10,id=-1,t=now;
 for(let k=0;k<tracks.length;k++){
  const tr=tracks[k];if(tr.speed<minSpeed)continue;
  if(flow){
   if(now<tr.a||now>tr.b)continue;
   const p=point(tr,now),d=(p[0]-x)**2+(p[1]-y)**2;
   if(d<best){id=k;best=d}
  }else{
   for(let j=tr.start/3;j<tr.last/3;j++){
    const dx=px[j+1]-px[j],dy=py[j+1]-py[j],rx=x-px[j],ry=y-py[j];
    const f=clamp((rx*dx+ry*dy)/(dx*dx+dy*dy||1),0,1),d=(rx-f*dx)**2+(ry-f*dy)**2;
    if(d<best){id=k;best=d;t=tr.a+(j-tr.start/3+f)*2}
   }
  }
 }
 now=t;select(id);if(id>=0)setSpin(false);
}
function fill(el){
 el.style.setProperty('--p',100*(el.value-el.min)/(el.max-el.min)+'%');
}
function setPlay(on){
 playing=on&&flow;icon($('#play'),playing?'pause':'play');$('#play').setAttribute('aria-label',playing?'Pause':'Play');
}
function setSpin(on){spin=on;pressed($('#spin'),spin);dirty=true;if(spin)markView(0)}
function setFlow(on){
 flow=on;$('#motion').hidden=!on;
 all('#mode button').forEach((b,i)=>pressed(b,i===Number(!on)));
 for(const el of all('footer button,footer input,footer select'))el.disabled=!on;
 $('#brightness').min=flow?0:1;
 if(!flow&&opacity===0){$('#brightness').value=40;settings()}
 setPlay(on);dirty=true;
}
function seek(v){setPlay(false);replay=false;now=clamp(v,0,end);paint=true}
$('#play').onclick=()=>{if(!playing&&now>=end)now=0;replay=false;setPlay(!playing)};
$('#prev').onclick=()=>seek(now-2);$('#next').onclick=()=>seek(now+2);
$('#time').oninput=e=>seek(+e.target.value);
$('#loop').onclick=()=>{loop=!loop;pressed($('#loop'),loop)};
$('#inspect .close').onclick=()=>select(-1);
$('#replay').onclick=()=>{
 if(selected<0)return;
 now=tracks[selected].a;replay=true;setFlow(true);setPlay(true);
};
all('#mode button').forEach((el,i)=>el.onclick=()=>{select(-1);setFlow(i===0)});
function settings(){
 colour=$('#color').selectedIndex;opacity=+$('#brightness').value/100;minSpeed=+$('#filter').value;tail=+$('#tails').value;
 lut=palette(maps[colour]);
 $('#gradient').style.background=colour===2?'linear-gradient(90deg,#36b8ff 50%,#ff6d53 50%)':'linear-gradient(90deg,'+maps[colour].map(rgb).join(',')+')';
 all('.ends span').forEach((el,i)=>el.textContent=legends[colour][i]);
 all('aside input').forEach((el,i)=>{fill(el);el.previousElementSibling.querySelector('output').textContent=el.value+['%',' ms',' mm/s'][i]});
 $('#count').textContent=fmt(tracks.reduce((sum,tr)=>sum+(tr.speed>=minSpeed),0));
 if(selected>=0&&tracks[selected].speed<minSpeed)select(-1);
 dirty=true;
}
all('aside input,#color').forEach(el=>el.oninput=settings);
function markView(index){all('#views .seg button').forEach((b,i)=>pressed(b,i===index))}
function view(i=0){
 setSpin(false);[yaw,pitch]=[[.36,-.18],[0,0],[Math.PI/2,0],[0,Math.PI/2]][i];
 zoom=1;panX=panY=0;markView(i);dirty=true;
}
all('#views .seg button').forEach((el,i)=>el.onclick=()=>view(i));
$('#home').onclick=()=>view();$('#spin').onclick=()=>setSpin(!spin);
function magnify(f,x=W*.5,y=H*.495){
 const z=clamp(zoom*f,.38,20),r=z/zoom;
 panX=(x-W*.5)*(1-r)+panX*r;panY=(y-H*.495)*(1-r)+panY*r;zoom=z;dirty=true;
}
$('#zin').onclick=()=>magnify(1.25);$('#zout').onclick=()=>magnify(.8);
$('#reset').onclick=()=>{
 view();select(-1);seek(148);$('#brightness').min=0;$('#color').selectedIndex=0;
 all('aside input').forEach(el=>el.value=el.defaultValue);
 $('#speed').value='.025';loop=true;pressed($('#loop'),true);settings();setFlow(true);
};
function panel(show){
 $('#panel').hidden=!show;$('#show').hidden=show;$('main').classList.toggle('wide',!show);
}
$('#hide').onclick=()=>panel(false);$('#show').onclick=()=>panel(true);
const compact=matchMedia('(max-width:860px), (max-height:510px)');
panel(!compact.matches);compact.onchange=()=>panel(!compact.matches);
for(const [btn,target] of [['data','dataset'],['help','guide']]){
 const dialog=$('#'+target);
 $('#'+btn).onclick=()=>dialog.showModal();dialog.querySelector('button').onclick=()=>dialog.close();
 dialog.onclick=e=>{if(e.target===dialog&&e.target.closest('dialog')&&!dialog.matches(':hover'))dialog.close()};
}
$('#full').hidden=!document.fullscreenEnabled;
$('#full').onclick=async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()};
document.onfullscreenchange=()=>{const title=document.fullscreenElement?'Exit full screen':'Full screen';$('#full').title=title;$('#full').setAttribute('aria-label',title)};
let dragging=false,moved=false,origin;
const pointers=new Map();
plot.oncontextmenu=e=>e.preventDefault();
plot.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*(e.deltaMode? .035:.0017)),e.offsetX,e.offsetY)};
plot.onpointerdown=e=>{
 if(compact.matches&&!$('#panel').hidden){panel(false);return}
 plot.setPointerCapture(e.pointerId);pointers.set(e.pointerId,[e.offsetX,e.offsetY]);
 if(pointers.size===1){moved=false;origin=[e.offsetX,e.offsetY]}else moved=true;
};
plot.onpointermove=e=>{
 const p=pointers.get(e.pointerId);if(!p)return;
 const x=e.offsetX,y=e.offsetY,dx=x-p[0],dy=y-p[1];
 if(!moved&&Math.hypot(x-origin[0],y-origin[1])<3)return;
 moved=dragging=true;setSpin(false);
 if(pointers.size>1){
  const q=[...pointers.values()].find(v=>v!==p);
  const f=Math.hypot(x-q[0],y-q[1])/Math.max(1,Math.hypot(p[0]-q[0],p[1]-q[1]));
  magnify(f,(p[0]+q[0])/2,(p[1]+q[1])/2);panX+=dx/2;panY+=dy/2;
 }else if(e.shiftKey||e.buttons===2){panX+=dx;panY+=dy}
 else{yaw+=dx*.007;pitch=clamp(pitch+dy*.007,-Math.PI/2,Math.PI/2);markView(0)}
 pointers.set(e.pointerId,[x,y]);dirty=true;
};
plot.onpointerup=plot.onpointercancel=e=>{
 if(!pointers.delete(e.pointerId))return;
 if(!pointers.size){
  if(!moved&&e.type==='pointerup')pick(e.offsetX,e.offsetY);
  if(dragging)dirty=true;dragging=false;
 }
};
window.addEventListener('keydown',e=>{
 if($('dialog[open]')||e.altKey||e.metaKey||e.ctrlKey)return;
 if(e.key==='Escape'){select(-1);if(compact.matches)panel(false);return}
 if(e.target.matches('input,select'))return;
 if(e.key.toLowerCase()==='r')view();
 if(e.key===' '&&!e.target.matches('button')){e.preventDefault();$('#play').click()}
 if(e.key==='ArrowLeft')$('#prev').click();if(e.key==='ArrowRight')$('#next').click();
});
let last=performance.now();
function tick(ms){
 const dt=clamp(ms-last,0,120);last=ms;
 if(!$('dialog[open]')){
  if(playing){
   now+=dt*Number($('#speed').value);paint=true;
   if(replay&&selected>=0&&now>=tracks[selected].b){now=tracks[selected].b;setPlay(false);replay=false}
   if(now>=end){if(loop)now%=end;else{now=end;setPlay(false)}}
  }
  if(spin){yaw+=dt*.00018;dirty=true}
 }
 if((dirty||paint)&&W&&H)draw();
 requestAnimationFrame(tick);
}
resize();settings();view();setPlay(playing);draw();requestAnimationFrame(tick);

}
