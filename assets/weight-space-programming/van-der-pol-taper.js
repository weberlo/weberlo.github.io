import { radianLabel } from './figure-math.js';

const root = document.getElementById('vdp-taper');

// Do the RK4 integrations only when the reader approaches the figure in the appendix.
function initialize() {
  const get=id=>root.querySelector('#vt-'+id);
  const maps=[get('square'),get('disc')], plots=[get('p'),get('g')];
  const angle=get('angle'), slider=get('offset');
  // Astra samples 251 offsets for each of 13 equally spaced normal directions.
  const d=.032, k=125, n=2*k+1, m=13, pi=Math.PI;
  const directions=Array.from({length:m},(_,i)=>[Math.cos(i*pi/m),Math.sin(i*pi/m)]);
  directions.forEach((_,i)=>angle.add(new Option(radianLabel(i, m),String(i))));
  const fmt=(x,p=2)=>(Math.abs(x)<.5*10**(-p)?0:x).toFixed(p).replace('-','−');
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const acc=(x,v)=>.387*(1-x*x)*v-x;
  function endpoint(x,v) {
    const h=5/128;
    for(let j=0;j<128;j++) {
      const b=acc(x,v), u=v+h*b/2, c=acc(x+h*v/2,u);
      const w=v+h*c/2, e=acc(x+h*u/2,w), z=v+h*e;
      const f=acc(x+h*w,z);
      x+=h/6*(v+2*u+2*w+z);
      v+=h/6*(b+2*c+2*e+f);
    }
    return x;
  }
  function windowAt(r) {
    if(r<=2.85) return 1;
    if(r>=4) return 0;
    const t=(4-r)/1.15;
    return t**4*(35+t*(-84+t*(70-20*t)));
  }
  // The square is integrated on its exact chord to avoid a staircase at oblique angles.
  function chord(c,s,q) {
    let a=-Infinity,b=Infinity;
    for(const [origin,slope] of [[q*c,-s],[q*s,c]]) {
      if(Math.abs(slope)<1e-12) {
        if(Math.abs(origin)>2) return null;
      } else {
        const p=(-2-origin)/slope,r=(2-origin)/slope;
        a=Math.max(a,Math.min(p,r));b=Math.min(b,Math.max(p,r));
      }
    }
    return a<b?[a,b]:null;
  }
  // Apply the discrete ramp to the integral. The 1/26 angular weight belongs
  // to the later backprojection sum and is not part of the plotted curves.
  const kernel=Float64Array.from({length:n},(_,j)=>j===0?pi/2:(j%2?-2/(pi*j*j):0));
  function ramp(y) {
    return y.map((_,i)=>{
      let a=0;
      for(let j=0;j<n;j++) a+=y[j]*kernel[Math.abs(i-j)];
      return a/d;
    });
  }
  const cache=new Map();
  function profiles(index) {
    if(cache.has(index)) return cache.get(index);
    const [c,s]=directions[index],cut=new Float64Array(n),taper=new Float64Array(n);
    // Both maps are odd under simultaneous inversion of position and velocity.
    for(let i=1;i<k;i++) {
      const q=i*d, limits=chord(c,s,q);
      if(limits) {
        const [a,b]=limits,h=(b-a)/160;
        let total=0;
        for(let j=0;j<160;j++) {
          const t=a+(j+.5)*h;
          total+=endpoint(q*c-t*s,q*s+t*c);
        }
        cut[k+i]=total*h;
        cut[k-i]=-cut[k+i];
      }
      let total=0;
      for(let j=-k+1;j<k;j++) {
        if(i*i+j*j>=k*k) continue;
        const t=j*d;
        total+=endpoint(q*c-t*s,q*s+t*c)*windowAt(Math.sqrt(t*t+q*q));
      }
      taper[k+i]=d*total;
      taper[k-i]=-taper[k+i];
    }
    const data=[[cut,taper],[ramp(cut),ramp(taper)]];
    cache.set(index,data);
    return data;
  }
  // A common color scale and common physical coordinates keep the two squares identical.
  const side=400,field=new Float32Array(side*side),mask=new Float32Array(side*side);
  for(let j=0;j<side/2;j++) for(let i=0;i<side;i++) {
    const x=(i+.5)*8/side-4,v=4-(j+.5)*8/side,r=Math.hypot(x,v);
    if(r>=4) continue;
    const p=j*side+i, opposite=side*side-1-p;
    field[p]=endpoint(x,v);field[opposite]=-field[p];
    mask[p]=mask[opposite]=windowAt(r);
  }
  const style = getComputedStyle(root);
  const palette = {};
  for (const key of ['background','foreground','ink','rule','zero','hard','soft','neg','pos']) {
    palette[key] = style.getPropertyValue('--'+key).trim();
  }
  const rgb = hex => hex.slice(1).match(/../g).map(channel => parseInt(channel,16));
  const bg=rgb(palette.background),negative=rgb(palette.neg),positive=rgb(palette.pos);
  const rasters=[0,1].map(method=>{
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=side;
    const ctx=canvas.getContext('2d'),img=ctx.createImageData(side,side);
    for(let p=0;p<field.length;p++) {
      const i=p%side,j=Math.floor(p/side);
      const w=method?mask[p]:+(i>=side/4&&i<3*side/4&&j>=side/4&&j<3*side/4);
      const f=w*field[p]/2.2,tone=f<0?negative:positive;
      for(let ch=0;ch<3;ch++) img.data[4*p+ch]=bg[ch]+(tone[ch]-bg[ch])*Math.min(1,Math.abs(f));
      img.data[4*p+3]=255;
    }
    ctx.putImageData(img,0,0);
    return canvas;
  });
  function context(canvas) {
    const {width:W,height:H}=canvas.getBoundingClientRect(),ratio=Math.min(3,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(W*ratio)) canvas.width=Math.round(W*ratio);
    if(canvas.height!==Math.round(H*ratio)) canvas.height=Math.round(H*ratio);
    const ctx=canvas.getContext('2d');
    ctx.setTransform(canvas.width/W,0,0,canvas.height/H,0,0);ctx.clearRect(0,0,W,H);
    ctx.font='11.5px '+getComputedStyle(root).fontFamily;
    ctx.textAlign='center';ctx.textBaseline='middle';ctx.lineCap='round';ctx.lineJoin='round';
    ctx.setLineDash([]);ctx.fillStyle=palette.ink;
    return [ctx,W,H];
  }
  function segment(ctx,x,y,X,Y,color,width=1,dash=[]) {
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);
    ctx.moveTo(x,y);ctx.lineTo(X,Y);ctx.stroke();ctx.setLineDash([]);
  }
  function dot(ctx,x,y,r,color) {
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*pi);ctx.fill();
  }
  function geometry(W) {
    const size=W-(W<200?38:45);
    return {cx:W/2+5,cy:W/2-4,unit:size/8,size};
  }
  function drawMap(canvas,method,c,s,q) {
    const [ctx,W]=context(canvas);
    const {cx,cy,unit,size}=geometry(W),X=t=>cx+t*unit,Y=t=>cy-t*unit;
    ctx.drawImage(rasters[method],X(-4),Y(4),size,size);
    ctx.strokeStyle=palette.rule;ctx.lineWidth=1;ctx.strokeRect(X(-4),Y(4),size,size);
    const ticks=W<200?[-4,0,4]:[-4,-2,0,2,4];
    for(const t of ticks) {
      const label=String(t).replace('-','−');
      ctx.fillText(label,X(t),Y(-4)+13);
      ctx.textAlign='right';ctx.fillText(label,X(-4)-5,Y(t));ctx.textAlign='center';
    }
    ctx.font='italic 15px Georgia,serif';
    ctx.fillText('x',X(4)+9,Y(-4)+1);
    ctx.fillText('v',X(-4),Y(4)-9);
    function outline(width) {
      ctx.strokeStyle=palette.background;ctx.lineWidth=width+1.5;
      ctx.globalAlpha=.64;ctx.stroke();ctx.globalAlpha=1;
      ctx.strokeStyle=palette.ink;ctx.lineWidth=width;ctx.stroke();
    }
    if(method) {
      for(const radius of [4,2.85]) {
        ctx.beginPath();ctx.arc(cx,cy,radius*unit,0,2*pi);
        ctx.setLineDash(radius===4?[]:[4,3]);outline(radius===4?1:1.2);
      }
    }
    ctx.setLineDash([]);ctx.beginPath();ctx.rect(X(-2),Y(2),4*unit,4*unit);outline(1.25);
    const reach=Math.sqrt(Math.max(0,16-q*q)),span=method?[-reach,reach]:chord(c,s,q);
    const xy=t=>[X(q*c-t*s),Y(q*s+t*c)];
    ctx.save();ctx.beginPath();ctx.rect(X(-4),Y(4),size,size);ctx.clip();
    segment(ctx,...xy(-7),...xy(7),palette.foreground,1.2,[2,3.5]);
    if(span) {
      const a=xy(span[0]),b=xy(span[1]);
      segment(ctx,...a,...b,palette.background,3.8);
      segment(ctx,...a,...b,palette.foreground,1.7);
      for(const pt of [a,b]) {
        dot(ctx,...pt,3.4,palette.background);dot(ctx,...pt,2.3,palette.foreground);
      }
    }
    ctx.restore();
  }
  const left=33,right=11;
  function drawTrack(canvas,index,data,j,c,s) {
    const [ctx,W,H]=context(canvas),width=W-left-right;
    const limit=[1,2,3,4,5,6,8,10,12,15,20,25,30,40,50].find(a=>data.every(row=>Math.max(...row)<=a))||60;
    const top=10,bottom=H-(index?24:10),mid=(top+bottom)/2;
    const X=t=>left+(t+4)*width/8,Y=t=>mid-(bottom-top)*t/(2*limit);
    for(const t of [-limit,0,limit]) {
      segment(ctx,left,Y(t),W-right,Y(t),t===0?palette.zero:palette.rule);
      ctx.textAlign='right';ctx.fillText(String(t).replace('-','−'),left-7,Y(t));
    }
    ctx.textAlign='center';
    for(let t=-4;t<=4;t+=W<475?2:1) {
      segment(ctx,X(t),top,X(t),bottom,palette.rule);
      if(index) ctx.fillText(String(t).replace('-','−'),X(t),bottom+15);
    }
    const boundary=2*(Math.abs(c)+Math.abs(s));
    for(const t of [-boundary,boundary]) segment(ctx,X(t),top,X(t),bottom,palette.zero,1,[3,4]);
    const x=X((j-k)*d);
    segment(ctx,x,top,x,bottom,palette.ink,1.1);
    data.forEach((row,method)=>{
      const color=method?palette.soft:palette.hard;
      ctx.beginPath();ctx.setLineDash(method?[]:[5,3]);ctx.strokeStyle=color;ctx.lineWidth=2;
      row.forEach((v,i)=>ctx.lineTo(X((i-k)*d),Y(v)));
      ctx.stroke();ctx.setLineDash([]);
      get((index?'g':'p')+method).textContent=fmt(row[j]);
    });
    data.forEach((row,method)=>{
      const y=Y(row[j]);
      if(method) {
        dot(ctx,x,y,4.5,palette.background);dot(ctx,x,y,3.2,palette.soft);
      } else {
        ctx.fillStyle=palette.background;ctx.fillRect(x-4.7,y-4.7,9.4,9.4);
        ctx.fillStyle=palette.hard;ctx.fillRect(x-3.6,y-3.6,7.2,7.2);
      }
    });
  }
  function draw() {
    if(maps[0].clientWidth<50) return;
    const i=+angle.value,[c,s]=directions[i],sample=+slider.value,q=sample*d;
    const data=profiles(i);
    get('direction').textContent=(i+1)+'/13';
    get('s').textContent=fmt(q,3);
    slider.setAttribute('aria-valuetext',fmt(q,3));
    maps.forEach((canvas,h)=>drawMap(canvas,h,c,s,q));
    plots.forEach((canvas,h)=>drawTrack(canvas,h,data[h],sample+k,c,s));
  }
  function announce() {
    get('summary').textContent = 'Offset '+get('s').textContent+
      '. Cutoff and tapered line integrals '+get('p0').textContent+' and '+get('p1').textContent+
      '. Filtered values '+get('g0').textContent+' and '+get('g1').textContent+'.';
  }
  slider.addEventListener('input',draw);
  slider.addEventListener('change',announce);
  angle.addEventListener('change',()=>{draw();announce()});
  for(const canvas of [...maps,...plots]) {
    function pick(e) {
      const box=canvas.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
      let offset;
      if(maps.includes(canvas)) {
        const {cx,cy,unit}=geometry(box.width),[c,s]=directions[+angle.value];
        offset=((x-cx)*c+(cy-y)*s)/unit;
      } else offset=8*(x-left)/(box.width-left-right)-4;
      slider.value=clamp(Math.round(offset/d),-k,k);
      draw();
    }
    canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);pick(e)});
    canvas.addEventListener('pointermove',e=>{if(canvas.hasPointerCapture(e.pointerId)) pick(e)});
    canvas.addEventListener('pointerup',e=>{pick(e);announce()});
  }
  draw();
  announce();
  new ResizeObserver(draw).observe(root);
  document.fonts.ready.then(draw);
}

root.querySelector('[data-explorer]').hidden = false;
const observer = new IntersectionObserver(entries => {
  if (entries.some(entry => entry.isIntersecting)) {
    observer.disconnect();
    initialize();
  }
}, {rootMargin: '600px 0px'});
observer.observe(root);
