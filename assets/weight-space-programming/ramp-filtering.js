const root = document.getElementById("ramp-filtering");
const byId = id => root.querySelector("#rb-" + id);
const maps = ["original","raw","ramp"].map(byId);
const countSlider = byId("n"), heightSlider = byId("y"), match = byId("match");
const d = Math.sqrt(3)/6;
const hills = [[-.5,-d,.285,.285],[.5,-d,.285,.285],[0,2*d,.15,.38]];
const clip = (v,lo,hi) => Math.max(lo,Math.min(hi,v));
const fmt = (v,k) => (Math.abs(v)<.5*10**(-k)?0:v).toFixed(k).replace("-","−");
let n = 13, y = -.289, equal = true, fields, surfaces, factors, extent;
let palette, pending = 0, updateQuality = 0;

function original(x,y) {
  let z = 0;
  for (const [cx,cy,a,b] of hills) {
    const t = 1 - ((x-cx)/a)**2 - ((y-cy)/b)**2;
    if (t>0) z += t*t;
  }
  return z;
}

function direction(j,n) {
  const angle = Math.PI*j/n, a = Math.cos(angle), b = Math.sin(angle);
  const parts = hills.map(([x,y,w,h]) => {
    const r = Math.hypot(w*a,h*b);
    return {c:a*x+b*y, inv:1/r, p:8*w*h/(15*r), g:8*w*h/(3*r*r)};
  });
  return {a,b,parts};
}

// Closed forms of P/2 and (H dP/ds)/2, with angular-frequency multiplier |omega|.
// Both accumulators are averaged over the same angles and the same line offsets.
function profiles(dir,s) {
  let raw = 0, ramp = 0;
  for (let i=0;i<3;i++) {
    const p = dir.parts[i], t = Math.abs(s-p.c)*p.inv, z = t*t;
    if (z<=1) {
      raw += p.p*(1-z)**2.5;
      ramp += p.g*(.375-z*(1.5-z));
    } else {
      // Negative tails outside a hill cancel other angles' contributions.
      ramp += p.g*(.375-z*.5+t*(z-1)/(t+Math.sqrt(z-1)));
    }
  }
  return [raw,ramp];
}

function reconstruct(n,steps) {
  const width = steps+1, length = width*width;
  const target = new Float32Array(length), raw = new Float32Array(length), ramp = new Float32Array(length);
  for (let i=0,p=0;i<width;i++) {
    for (let j=0;j<width;j++,p++) target[p]=original(2*j/steps-1,1-2*i/steps);
  }
  // Linear interpolation of dense one-dimensional samples is shared by all pixels.
  const resolution=1024, bins=3*resolution+1;
  const P=new Float64Array(bins), Q=new Float64Array(bins);
  for (let j=0;j<n;j++) {
    const dir=direction(j,n);
    for (let k=0;k<bins;k++) {
      const v=profiles(dir,k/resolution-1.5);
      P[k]=v[0]/n; Q[k]=v[1]/n;
    }
    const dx=resolution*2*dir.a/steps;
    for (let i=0,p=0;i<width;i++) {
      let u=resolution*(1.5-dir.a+dir.b*(1-2*i/steps));
      for (let col=0;col<width;col++,p++,u+=dx) {
        const k=Math.floor(u), f=u-k;
        raw[p]+=P[k]+f*(P[k+1]-P[k]);
        ramp[p]+=Q[k]+f*(Q[k+1]-Q[k]);
      }
    }
  }
  let topP=0,topQ=0,minQ=0;
  for (let k=0;k<length;k++) {
    topP=Math.max(topP,raw[k]);topQ=Math.max(topQ,ramp[k]);minQ=Math.min(minQ,ramp[k]);
  }
  return {n,steps,values:[target,raw,ramp],peaks:[1,topP,topQ],minQ};
}

// Match the legend to the two curves and use one scale for all three maps.
const style = getComputedStyle(root);
const color = key => style.getPropertyValue(key).trim().slice(1).match(/../g).map(pair => parseInt(pair,16));
const colors = [[255,255,255], color("--ink"), color("--sub"), [51,156,255], [243,136,59], color("--raw"), color("--ramp")];
const typeface = style.fontFamily;
const blend=(u,v,t)=>u.map((a,i)=>Math.round(a+(v[i]-a)*t));
const rgb=c=>"rgb("+c.join(",")+")";
function renderSurfaces() {
  const [bg,ink,,positive,negative]=colors;
  const zero=blend(bg,ink,.035);
  factors=fields.peaks.map(v=>equal?1/v:1);
  const high=equal?1:Math.max(1,Math.ceil(fields.peaks[2]*2)/2);
  const low=Math.min(-.25,-Math.ceil(-fields.minQ*factors[2]*4)/4);
  extent=[low,high];
  // A signed square-root color scale exposes low-amplitude streaks without clipping.
  const upper=Math.sqrt(high), lower=-Math.sqrt(-low);
  const tone=t=>t<0?blend(zero,blend(negative,ink,.2),Math.min(1,-t)):
    t<.65?blend(zero,positive,t/.65*.86):blend(blend(zero,positive,.86),blend(positive,ink,.64),(t-.65)/.35);
  const toUnit=v=>(Math.sign(v)*Math.sqrt(Math.abs(v))-lower)/(upper-lower);
  const shades=Array.from({length:2049},(_,k)=>tone((lower+(upper-lower)*k/2048)/upper));
  palette={toUnit,shades};
  const w=fields.steps+1;
  surfaces=fields.values.map((values,index)=>{
    const canvas=document.createElement("canvas");
    canvas.width=canvas.height=w;
    const c=canvas.getContext("2d"), data=c.createImageData(w,w);
    for (let p=0,k=0;p<values.length;p++) {
      const sh=shades[clip(Math.round(2048*toUnit(values[p]*factors[index])),0,2048)];
      data.data[k++]=sh[0];data.data[k++]=sh[1];data.data[k++]=sh[2];data.data[k++]=255;
    }
    c.putImageData(data,0,0);return canvas;
  });
  byId("units").textContent=equal?"Relative Height":"Height";
}
function frame(canvas) {
  const {width:w,height:h}=canvas.getBoundingClientRect();
  const ratio=Math.min(2.5,window.devicePixelRatio||1);
  const W=Math.max(1,Math.round(w*ratio)),H=Math.max(1,Math.round(h*ratio));
  if(canvas.width!==W||canvas.height!==H) {canvas.width=W;canvas.height=H}
  const c=canvas.getContext("2d");
  c.setTransform(W/Math.max(w,1),0,0,H/Math.max(h,1),0,0);
  c.clearRect(0,0,w,h); c.lineJoin="round";
  c.font="12px "+typeface;c.textBaseline="middle";c.textAlign="center";
  return {c,w,h};
}
function line(c,x,y,X,Y,color,width,dash=[]) {
  c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.lineWidth=width;
  c.setLineDash(dash);c.strokeStyle=color;c.stroke();c.setLineDash([]);
}
function drawMaps() {
  maps.forEach((map,i)=>{
    const {c,w,h}=frame(map);
    c.drawImage(surfaces[i],0,0,w,h);
    const py=clip((1-y)*h/2,1,h-1);
    line(c,0,py,w,py,rgb(colors[0]),2.6,[5,4]);
    line(c,0,py,w,py,rgb(colors[1]),1.1,[5,4]);
    c.beginPath(); c.arc(w/2,py,3.5,0,2*Math.PI);
    c.fillStyle=rgb(colors[1]);c.fill();c.strokeStyle=rgb(colors[0]);c.lineWidth=1.5;c.stroke();
  });
}
const short=t=>String(+t.toFixed(2)).replace("-","−");
function drawScale() {
  const {c,w}=frame(byId("scale")), [lo,hi]=extent;
  const start=21, span=w-start-14;
  const gradient=c.createLinearGradient(start,0,start+span,0);
  for(let i=0;i<=128;i++)gradient.addColorStop(i/128,rgb(palette.shades[i*16]));
  c.fillStyle=gradient;c.fillRect(start,1,span,9);
  const labels=w<240?[lo,0,hi === 1 ? .25 : .5,hi]:[lo,0,.1,hi === 1 ? .4 : .5,hi];
  c.fillStyle=rgb(colors[2]);
  for(const v of labels) {
    const x=start+span*palette.toUnit(v);
    line(c,x,9,x,12,rgb(colors[2]),.8);
    c.fillText(short(v),x,23);
  }
}
function drawSlice() {
  const {c,w,h}=frame(byId("section"));
  const [bg,ink,muted,,,rawColor,rampColor]=colors;
  const [low,high]=extent, left=42,right=w-12,top=11,bottom=h-24;
  const X=x=>left+(x+1)*(right-left)/2, Y=v=>bottom-(v-low)*(bottom-top)/(high-low);
  const grid=rgb(blend(bg,ink,.12));
  c.fillStyle=rgb(muted);c.textAlign="right";
  const step=high-low > 2 ? .5 : .25;
  const ticks=[low];
  for(let v=Math.ceil(low/step)*step;v<=high;v+=step)if(v>low)ticks.push(v);
  for (const v of ticks) {
    line(c,left,Y(v),right,Y(v),v===0?rgb(blend(bg,ink,.4)):grid,v===0?1.2:.85);
    if(v===low||Y(low)-Y(v)>13) c.fillText(short(v),left-7,Y(v));
  }
  c.textAlign="center";
  for(const x of [-1,-.5,0,.5,1]) {
    line(c,X(x),top,X(x),bottom,grid,.85);c.fillText(short(x),X(x),bottom+14);
  }
  const m=fields.steps,row=(1-y)*m/2,r0=Math.min(m-1,Math.floor(row)),f=row-r0;
  const draw=(i,color,lineWidth,dash)=>{
    const v=fields.values[i];
    c.beginPath();
    for(let k=0;k<=m;k++) {
      const a=r0*(m+1)+k;
      const value=(v[a]*(1-f)+v[a+m+1]*f)*factors[i];
      if(k===m/2)byId("v"+i).textContent=fmt(value,3);
      c.lineTo(X(2*k/m-1),Y(value));
    }
    c.setLineDash(dash);c.strokeStyle=rgb(color);c.lineWidth=lineWidth;c.stroke();c.setLineDash([]);
  };
  draw(1,rawColor,2.4,[]);draw(2,rampColor,3.1,[]);draw(0,ink,1.5,[5,4]);
}
function repaint(quality=0) {
  if(!root.isConnected || !maps[0].clientWidth)return;
  const rebuild=!fields||fields.n!==n||fields.steps<quality;
  if(rebuild)fields=reconstruct(n,quality||320);
  if(rebuild || !surfaces)renderSurfaces();
  byId("count").textContent=String(n);
  byId("yvalue").textContent=fmt(y,3);
  drawMaps();drawScale();drawSlice();
}
function schedule(steps) {
  updateQuality=Math.max(updateQuality,steps);
  if(pending)return;
  pending=requestAnimationFrame(()=>{
    pending=0;
    const res=updateQuality;updateQuality=0;
    repaint(res);
  });
}
function commit() {
  repaint(320);
  byId("status").textContent=n+" angles. Horizontal slice at "+fmt(y,3)+
    (equal?". Each panel scaled to unit peak.":". Absolute heights.")+
    " Heights at the center of this slice, original, unfiltered and ramp-filtered, "+
    [0,1,2].map(i=>byId("v"+i).textContent).join(", ")+".";
}
countSlider.oninput=()=>{n=countSlider.valueAsNumber;schedule(152)};
countSlider.onchange=commit;
heightSlider.oninput=()=>{y=heightSlider.valueAsNumber;schedule(0)};
heightSlider.onchange=commit;
match.onchange=()=>{equal=match.checked;surfaces=null;commit()};
for(const map of maps) {
  const pick=e=>{
    const box=map.getBoundingClientRect();
    y=Math.round(1000*clip(1-2*(e.clientY-box.top)/box.height,-1,1))/1000;
    heightSlider.value=y;schedule(0);
  };
  map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);pick(e)};
  map.onpointermove=e=>{if(map.hasPointerCapture(e.pointerId))pick(e)};
  map.onlostpointercapture=commit;
}
root.querySelector("[data-explorer]").hidden = false;
countSlider.value = n;
heightSlider.value = y;
match.checked = equal;
repaint(320);
new ResizeObserver(() => schedule(320)).observe(root);
document.fonts.ready.then(() => schedule(320));
