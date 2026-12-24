import { profiles, weights } from './radon-data.js';
import { radianLabel } from '../figure-math.js';

// The selected construction uses a rotated 251 × 251 grid, clipped to r < 4.
const d = .032, m = profiles.length, mu = .387;
const blue = '#225e9d', rose = '#a73e65', teal = '#096c65', ink = '#263d54';
const muted = '#53677b', grid = '#d8e2eb', white = '#fff';
const list = (n, fn) => Array.from({length: n}, (_, i) => fn(i));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const fmt = (v, digits = 2) => (Math.abs(v) < .5 * 10**-digits ? 0 : v).toFixed(digits).replace('-', '−');
const pair = (v, digits = 2) => '(' + v.map(x => fmt(x, digits)).join(', ') + ')';
const ticks = [-4,-2,0,2,4], domain = [-2,-1,0,1,2];
const offsets = list(251, i => (i-125)*d);
const axis = j => [Math.cos(j*Math.PI/m), Math.sin(j*Math.PI/m)];
const pos = (j,s,q) => {
  const [a,b] = axis(j);
  return [a*s-b*q,b*s+a*q];
};
const radius = (x,y) => Math.hypot(x,y);
const taper = r => {
  const t = clamp((4-r)/1.15,0,1);
  return t**4 * (35+t*(-84+t*(70-20*t)));
};

function integrate(x,v,n = 128,path = null) {
  const dt = 5/n;
  const acc = (x,v) => mu*(1-x*x)*v-x;
  if (path) path.push([x,v]);
  for (let i=0; i<n; i++) {
    const b=acc(x,v), x2=x+dt*v/2, v2=v+dt*b/2;
    const c=acc(x2,v2), x3=x+dt*v2/2, v3=v+dt*c/2;
    const e=acc(x3,v3), x4=x+dt*v3, v4=v+dt*e;
    x += dt/6*(v+2*v2+2*v3+v4);
    v += dt/6*(b+2*c+2*e+acc(x4,v4));
    if (path) path.push([x,v]);
  }
  return [x,v];
}

// The sampled ramp includes the angular quadrature factor. P already includes d.
function filter(p) {
  return p.map((v,i) => {
    let y = v*Math.PI/2;
    for (let k=1-i%2; k<p.length; k+=2) y -= 2*p[k]/(Math.PI*(i-k)**2);
    return y/(2*m*d);
  });
}
function interpolate(x,y,s) {
  let k=1;
  while (k<x.length-1 && s>x[k]) k++;
  return y[k-1]+(y[k]-y[k-1])*(s-x[k-1])/(x[k]-x[k-1]);
}
let first = 0;
for (const row of profiles) {
  row.first = first;
  row.g = row.p.map(filter);
  row.raw = row.g.map(y => row.knots.map(k => interpolate(offsets,y,k)));
  first += row.knots.length-2;
}
const width = first+2;
// Use the actual float32 parameters. Browser arithmetic is double precision.
function predict(x,v) {
  let a=weights[5*width], b=weights[5*width+1];
  for (let i=0; i<width; i++) {
    const h=Math.max(0,weights[2*i]*x+weights[2*i+1]*v+weights[2*width+i]);
    a+=h*weights[3*width+i];
    b+=h*weights[4*width+i];
  }
  return [a,b];
}
function sum(x,v,n) {
  if (n===m) return predict(x,v);
  let a=0,b=0;
  for (let j=0; j<n; j++) {
    const row=profiles[j], i=2*row.first, s=weights[i]*x+weights[i+1]*v;
    a+=interpolate(row.knots,row.values[0],s);
    b+=interpolate(row.knots,row.values[1],s);
  }
  return [a,b];
}

// The display raster stays in physical coordinates when the quadrature grid rotates.
// The directional integrals come from the full-resolution rotated grids in radon-data.
const maps = new Map();
function raster(key, limit, scale, fn) {
  if (maps.has(key)) return maps.get(key);
  const size = limit===4 ? 251 : 151;
  const images = [0,1].map(() => {
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=size;
    return canvas;
  });
  const buffers=images.map(c => c.getContext('2d').createImageData(size,size));
  for (let i=0; i<size; i++) for (let j=0; j<size; j++) {
    const x=limit*(2*j/(size-1)-1), y=limit*(1-2*i/(size-1));
    if (limit===4 && x*x+y*y>=16) continue;
    const value=fn(x,y);
    for (let k=0; k<2; k++) {
      const t=Math.min(1,Math.abs(value[k])/scale);
      const color=value[k]<0 ? [34,94,157] : [173,64,107];
      const data=buffers[k].data, index=(i*size+j)*4;
      for (let l=0;l<3;l++) data[index+l]=249+l+(color[l]-249-l)*t;
      data[index+3]=255;
    }
  }
  images.forEach((c,i) => c.getContext('2d').putImageData(buffers[i],0,0));
  maps.set(key,images);
  return images;
}
// Cache the long reference integrations once, including for error maps.
const referenceSamples = [];
function reference(x,v) {
  const index=Math.round((x+2)*37.5)+151*Math.round((v+2)*37.5);
  return referenceSamples[index] ||= integrate(x,v,1000);
}
function disk(windowed,k) {
  return raster('disk'+windowed,4,3,(x,v) => {
    const f=integrate(x,v), w=windowed?taper(radius(x,v)):1;
    return [f[0]*w,f[1]*w];
  })[k];
}

// Simple shared plotting primitives. All overlays and picking use the same transform.
function plot(canvas, xRange, yRange, square=false) {
  const rect=canvas.getBoundingClientRect();
  const w=Math.max(185,rect.width), h=Math.max(165,rect.height);
  const ratio=Math.min(3,window.devicePixelRatio||1);
  canvas.width=Math.round(w*ratio);
  canvas.height=Math.round(h*ratio);
  const c=canvas.getContext('2d');
  c.scale(ratio,ratio);
  const top=square?25:16, bottom=h-34, span=bottom-top;
  const left=square ? (w-span)/2 : 44, right=square ? (w+span)/2 : w-15;
  const X=x => left+(x-xRange[0])/(xRange[1]-xRange[0])*(right-left);
  const Y=y => bottom-(y-yRange[0])/(yRange[1]-yRange[0])*span;
  canvas._pick=(px,py) => [xRange[0]+clamp((px-left)/(right-left),0,1)*(xRange[1]-xRange[0]),
                         yRange[0]+clamp((bottom-py)/span,0,1)*(yRange[1]-yRange[0])];
  c.lineJoin=c.lineCap='round';
  const text=(s,x,y,align='center',color=muted,size=13) => {
    c.font=size+'px '+getComputedStyle(canvas).fontFamily;
    c.textAlign=align; c.textBaseline='middle'; c.fillStyle=color;
    c.fillText(s,x,y);
  };
  function path(points,color=blue,weight=2,dash=[]) {
    c.strokeStyle=color; c.lineWidth=weight; c.setLineDash(dash); c.beginPath();
    for (const [x,y] of points) c.lineTo(X(x),Y(y));
    c.stroke(); c.setLineDash([]);
  }
  function dot(x,y,color=rose,r=4,outline=white) {
    c.beginPath(); c.arc(X(x),Y(y),r,0,2*Math.PI);
    c.fillStyle=color; c.fill();
    if (outline) { c.lineWidth=1.4; c.strokeStyle=outline; c.stroke(); }
  }
  function ring(r,color,dash=[]) {
    c.beginPath(); c.arc(X(0),Y(0),X(r)-X(0),0,2*Math.PI);
    c.lineWidth=1.2; c.strokeStyle=color; c.setLineDash(dash); c.stroke(); c.setLineDash([]);
  }
  function axes(xs,ys,xlabel='s',ylabel='',drawGrid=true) {
    for (const x of xs) {
      if (drawGrid) path([[x,yRange[0]],[x,yRange[1]]],x===0?'#a9b9c8':grid,1);
      text(String(x).replace('-','−'),X(x),bottom+12);
    }
    for (const y of ys) {
      if (drawGrid) path([[xRange[0],y],[xRange[1],y]],y===0?'#a9b9c8':grid,1);
      text(String(y).replace('-','−'),left-6,Y(y),'right');
    }
    text(xlabel,(left+right)/2,h-6,'center',ink,14);
    if (ylabel) text(ylabel,left-4,8,'center',ink,14);
  }
  function image(bitmap) {
    const a=(right-left)/(bitmap.width-1), b=span/(bitmap.height-1);
    c.drawImage(bitmap,left-a/2,top-b/2,right-left+a,span+b);
  }
  const clip = render => {
    c.save(); c.beginPath(); c.rect(left,top,right-left,span); c.clip(); render(); c.restore();
  };
  return {c,X,Y,path,dot,ring,axes,image,text,clip,top,bottom,left,right,xRange,yRange};
}
function chart(canvas,xmax,ymax,xs,ys,xlabel='s') {
  const p=plot(canvas,[-xmax,xmax],[-ymax,ymax]);
  p.axes(xs,ys,xlabel);
  return p;
}
function plane(canvas,L=4,bitmap=null) {
  const p=plot(canvas,[-L,L],[-L,L],true);
  const labels=L===2?domain:ticks;
  if (bitmap) p.image(bitmap);
  p.axes(labels,labels,'x₀','v₀',!bitmap);
  if (L===4) {
    p.ring(4,'#8295aa');
    p.path([[-2,-2],[-2,2],[2,2],[2,-2],[-2,-2]],ink,1.4,[5,4]);
  }
  return p;
}
function chord(p,j,s) {
  const end=Math.sqrt(Math.max(0,16-s*s));
  const points=[pos(j,s,-end),pos(j,s,end)];
  p.path(points,white,4);
  p.path(points,teal,2.1);
}
const series=(x,y)=>x.map((s,i)=>[s,y[i]]);
function track(p,x,y,color) {
  p.path([[x,p.yRange[0]],[x,p.yRange[1]]],muted,1,[3,3]);
  p.dot(x,y,color,4.5);
}
function cursor(p,x,v) {
  p.dot(x,v,white,5,ink);
  p.dot(x,v,ink,2,null);
}
const stages = [
  ['sample','Sample','Rotate the grid and simulate the oscillator',
   'Pick one of 13 directions and a starting point. Astra ran 128 Runge–Kutta steps from each grid point inside the disk. The dashed square encloses the input domain.',
   'The blue segment shows the offset s. Moving by q along the green line takes you to the red starting point. Each of the 13 grids has 251 × 251 points spaced 0.032 apart. We show every eighth row and column.'],
  ['taper','Taper','Fade the endpoints outside the input square',
   'Multiply both outputs by a weight that depends on the starting radius. The farthest corner of the square lies at radius 2.83, just inside the region where the weight is one.',
   'Astra left every endpoint inside radius 2.85 unchanged. A smooth polynomial brings the weight to zero at radius 4, so each line integral has finite support.'],
  ['project','Project','Turn a picture into one curve',
   'Slide the green line across the disk. Each point on the curve is a sum along one line. Switch to the line profile to see what goes into that sum.',
   'Astra summed the tapered endpoints along each line and multiplied by 0.032, the spacing between samples. Repeating this at 251 offsets gives one Radon projection per output.'],
  ['filter','Filter','Recover a ridge from a projection',
   'Summing projections directly would blur the picture. Astra first applied a ramp filter. It emphasizes high frequencies, sharpening the features in the reconstruction.',
   'Astra multiplied the central projection sample by π/2, then subtracted samples at odd distances n with weight 2/(πn²) each. It divided by 2 × 13 × 0.032 to account for all directions and the grid spacing.'],
  ['spline','Spline','Replace the ridge with straight segments',
   'Astra put knots closer together where the curve bends sharply and where inputs are more likely to land. Both outputs share the same knots. Toggle the correction to see how it moves the segments.',
   'The knots divide the area under the density curve into equal parts. Astra adjusted the knot values using the curvature of the ridge to reduce error between knots.'],
  ['relu','ReLU','Turn each change of slope into one neuron',
   'Move from knot to knot. The selected neuron switches on when the projected input passes its knot. Its two output weights change the slopes of the position and velocity curves.',
   'The bias is the negative of the knot position. Adding the weighted hinges to a straight line reproduces the spline.'],
  ['sum','Sum','Add the ridges to predict the endpoint',
   'Add directions to see how stripes combine into a map. Pick any input to compare the prediction with the 1,000-step RK4 reference. At 13 directions the plot evaluates the saved network.',
   'Across 13 directions, 218 hinges share a single hidden layer. Two more ReLUs carry x₀ + 2 and v₀ + 2, which are nonnegative throughout the square. This gives 220 neurons and 1,102 weights and biases.'],
  ['select','Select','Choose the fastest qualifying candidate',
   'Astra submitted five networks. All five met the validation threshold of 10⁻⁵. The fourth ran fastest, even though the fifth had fewer neurons.',
   'The plots show the measurements returned during selection. The 220-neuron network later achieved a held-out test MSE of 8.5 × 10⁻⁶. Its median latency in the common timing run was 1.375 µs.']
];
const trials = [
  [2100,2.9186663633340633e-8,5.667],[396,4.138607344981885e-6,2.6665],
  [272,4.2570187553902006e-6,2.0205],[220,8.04746988873346e-6,1.25],[208,9.241337102921546e-6,1.334]
];

// Each include owns its controls. A single module and the drawing cache serve all instances.
function mount(root) {
  const initial=stages.findIndex(s=>s[0]===root.dataset.radon);
  const single=initial>=0;
  let index=Math.max(0,initial), animation=0, frame=0;
  const defaults=()=>({ j:2, s:48, q:-32, time:128, paint:1, k:0, r:340, windowed:true,
    corrected:true, density:false, chord:false, kernel:false, knot:13, count:1, x:100,v:-75, diff:false, trial:4 });
  let a=defaults();
  const body=root.querySelector('.radon-body');
  const get=name=>body.querySelector('.rd-'+name);
  const button=(cls,label)=>'<button type="button" class="rd-'+cls+'">'+label+'</button>';
  const panel='<div class="rd-panel"><div class="rd-plot"><strong></strong><canvas role="img"></canvas></div><div class="rd-detail"></div></div>';
  body.innerHTML=(single?'':'<div class="rd-steps" role="group" aria-label="Stage of construction">'+
    stages.map((s,i)=>button('step',s[1])).join('')+'</div>')+
    '<div><strong class="rd-subtitle" aria-live="polite"></strong><p class="rd-description"></p></div>'+
    '<div class="rd-panels">'+panel+panel+'</div>'+
    '<div class="rd-tools"></div><div class="rd-fields"></div>'+
    '<div class="rd-foot"></div>'+
    (single?'':'<div class="rd-row rd-nav">'+button('prev','← Back')+button('reset','Reset')+button('next','Next →')+'</div>');
  const [left,right]=body.querySelectorAll('canvas');
  const names=body.querySelectorAll('.rd-plot strong'), details=body.querySelectorAll('.rd-detail');
  const fields=get('fields'), tools=get('tools');
  const steps=body.querySelectorAll('.rd-step');
  let controls={}, pick=[];
  function stop() {
    cancelAnimationFrame(animation);
    animation=0;
    if (get('build')) get('build').textContent=a.count===13?'Replay sum':'Add ridges';
    if (get('play')) get('play').textContent=a.time===128?'Replay trajectory':'Play trajectory';
  }
  function buildMap() {
    if (animation) return stop();
    if (a.count===13) a.count=1;
    get('build').textContent='Pause';
    let last=performance.now();
    const tick=now=>{
      if (now-last>430) {
        last=now;
        a.count++;
        draw();
      }
      if (a.count===13) stop();
      else animation=requestAnimationFrame(tick);
    };
    draw();
    animation=requestAnimationFrame(tick);
  }
  function play() {
    if (animation) return stop();
    if (a.time===128) a.time=0;
    const start=performance.now()-a.time*35;
    get('play').textContent='Pause trajectory';
    const tick=now=>{
      a.time=clamp(Math.floor((now-start)/35),0,128);
      if (a.time===128) stop();
      else animation=requestAnimationFrame(tick);
      draw();
    };
    animation=requestAnimationFrame(tick);
  }
  function range(key,label,min,max,format) {
    const wrap=document.createElement('label');
    wrap.className='rd-range';
    wrap.innerHTML='<span class="rd-row"><span>'+label+'</span><output></output></span>'+
      '<input aria-label="'+label+'" type="range" step="1" min="'+min+'" max="'+max+'">';
    const input=wrap.querySelector('input');
    controls[key]={input,output:wrap.querySelector('output'),format};
    input.oninput=()=>{a[key]=+input.value;stop();adjust();draw();};
    fields.append(wrap);
  }
  function adjust() {
    const maxQ=Math.ceil(Math.sqrt(125**2-a.s**2))-1;
    if (index===0) {
      a.q=clamp(a.q,-maxQ,maxQ);
      controls.q.input.min=-maxQ;
      controls.q.input.max=maxQ;
    }
    if (index===5) {
      const n=profiles[a.j].knots.length-2;
      a.knot=Math.min(n,a.knot);
      controls.knot.input.max=n;
    }
  }
  function check(key,label) {
    const wrap=document.createElement('label');
    wrap.innerHTML='<input type="checkbox">'+label;
    const input=wrap.querySelector('input');
    input.checked=a[key];
    input.onchange=()=>{stop();a[key]=input.checked;draw();};
    tools.append(wrap);
  }
  function setStage(i) {
    stop();
    index=i;
    const stage=stages[i];
    get('subtitle').textContent=(single?'':(i+1)+'. ')+stage[2];
    get('description').textContent=stage[3];
    get('foot').textContent=stage[4];
    if (!single) {
      steps.forEach((el,k)=>el.setAttribute('aria-pressed',i===k));
      get('prev').disabled=i===0;
      get('next').textContent=i===7?'Start over ↺':stages[i+1][1]+' →';
    }
    tools.replaceChildren();
    fields.replaceChildren();
    controls={};
    if (i===0) {
      tools.innerHTML=button('play','Replay trajectory')+
        '<label>Grid <select aria-label="Sampling grid colors"><option>Points</option><option>Color by x(5)</option><option>Color by v(5)</option></select></label>'+
        '<span class="rd-muted">Time <output class="rd-time"></output> / 5</span>';
      const paint=tools.querySelector('select');
      paint.selectedIndex=a.paint;
      paint.onchange=()=>{a.paint=paint.selectedIndex;draw();};
      get('play').onclick=play;
      stop();
    } else if (i!==7) {
      const choices=document.createElement('div');
      choices.className='rd-choices';
      choices.setAttribute('role','group');
      choices.setAttribute('aria-label','Endpoint component');
      ['Position','Velocity'].forEach((label,k)=>{
        const item=document.createElement('label');
        item.innerHTML='<input type="radio" name="radon-output-'+root.dataset.instance+'">'+label;
        const input=item.firstElementChild;
        input.checked=a.k===k;
        input.onchange=()=>{a.k=k;draw();};
        choices.append(item);
      });
      tools.append(choices);
      if (i===1) check('windowed','Apply taper');
      if (i===2) check('chord','Line profile');
      if (i===3) check('kernel','Show filter weights');
      if (i===4) {
        check('corrected','Correct knot values');
        check('density','Show knot density');
      }
      if (i===6) {
        check('diff','Show error');
        const build=document.createElement('button');
        build.type='button'; build.className='rd-build'; build.textContent=a.count===13?'Replay sum':'Add ridges';
        build.onclick=buildMap;
        tools.append(build);
      }
      if ([1,2,6].includes(i)) {
        const scale=document.createElement('span');
        scale.className='rd-scale';
        scale.innerHTML='−3 <i></i> +3';
        tools.append(scale);
      }
    }
    tools.hidden=i===7;
    if ([0,2,3,4,5].includes(i)) range('j','Direction',0,12,v=>(v+1)+'/13 · '+radianLabel(v,m)+' rad');
    if ([0,2,3].includes(i)) {
      a.s=clamp(a.s,-124,124);
      range('s','Offset s',-124,124,v=>fmt(d*v,3));
    }
    if (i===0) {
      range('q','Along line q',-124,124,v=>fmt(d*v,3));
      range('time','RK4 step',0,128,v=>v+'/128');
    }
    if (i===1) range('r','Starting radius',0,400,v=>fmt(v/100));
    if (i===5) range('knot','Interior knot',1,20,v=>v+' of '+(profiles[a.j].knots.length-2));
    if (i===6) {
      range('count','Directions',1,13,v=>v+' of 13');
      range('x','Initial position',-200,200,v=>fmt(v/100));
      range('v','Initial velocity',-200,200,v=>fmt(v/100));
    }
    if (i===7) range('trial','Candidate',1,5,v=>v+' of 5 · '+trials[v-1][0].toLocaleString('en-US')+' neurons');
    adjust(); draw();
  }
  function describe(title1,title2,detail1,detail2) {
    [left,right].forEach((can,i)=>{
      names[i].textContent=i?title2:title1;
      details[i].innerHTML=i?detail2:detail1;
      can.setAttribute('aria-label',names[i].textContent+'. '+details[i].textContent);
      can.toggleAttribute('data-active',!!pick[i]);
    });
  }
  const span=(color,label)=>'<span class="rd-'+color+'">'+label+'</span>';
  function draw() {
    pick=[];
    for (const [key,{input,output,format}] of Object.entries(controls)) {
      input.value=a[key];
      output.value=format(a[key]);
      input.setAttribute('aria-valuetext',output.value);
    }
    const {j,k}=a, s=a.s*d, q=a.q*d, row=profiles[j];
    const label=k?'v(5)':'x(5)';
    const {knots,p,g}=row, A=knots.at(-1);
    const toOffset=x=>{a.s=clamp(Math.round(x/d),-124,124);};
    const [ux,uy]=axis(j);
    if (index===0) {
      const L=plane(left,4,a.paint?disk(false,a.paint-1):null), start=pos(j,s,q);
      get('foot').innerHTML=a.paint?
        'The blue segment shows the offset s. Move by q along the green line to reach the red point. Color shows final '+(a.paint===1?'position':'velocity')+' at t = 5, from '+span('blue','negative')+' to '+span('red','positive')+'. We show every eighth row and column of the 251 × 251 grid.':
        stages[0][4];
      for (let i=-120;i<=120;i+=8) for (let l=-120;l<=120;l+=8) {
        if (i*i+l*l<125**2) L.dot(...pos(j,d*i,d*l),a.paint?'#23466777':'#87a4bf',1.12,null);
      }
      chord(L,j,s);
      const foot=pos(j,s,0);
      L.path([[0,0],foot],blue,2.4);
      L.path([foot,start],teal,3.7);
      const tag=(p,t,color,dx,dy)=>{
        const x=L.X(p[0])+dx,y=L.Y(p[1])+dy;
        L.c.font='bold 15px '+getComputedStyle(left).fontFamily;
        L.c.textAlign='center';L.c.textBaseline='middle';
        L.c.strokeStyle=white;L.c.lineWidth=4;L.c.strokeText(t,x,y);
        L.text(t,x,y,'center',color,15);
      };
      if (Math.abs(s)>.7) tag(pos(j,s/2,0),'s',blue,-uy*10,-ux*10);
      if (Math.abs(q)>.7) tag(pos(j,s,q/2),'q',teal,ux*11,-uy*11);
      L.dot(...foot,blue,3);
      L.dot(...start,rose,5);
      pick[0]=(x,y)=>{toOffset(ux*x+uy*y);a.q=Math.round((-uy*x+ux*y)/d);};
      const path=[];
      integrate(...start,128,path);
      const B=Math.max(3,Math.ceil(Math.max(...path.flat().map(Math.abs))));
      const R=plot(right,[-B,B],[-B,B],true);
      const t=[-B,-Math.floor(B/2),0,Math.floor(B/2),B];
      R.axes(t,t,'x(t)','v(t)');
      R.path(path,'#afbdc9',1.5,[3,4]);
      R.path(path.slice(0,a.time+1),blue,2.35);
      for(let i=0;i<=a.time;i+=8) R.dot(...path[i],blue,2.4);
      R.dot(...start,rose,5);
      R.dot(...path[a.time],teal,5);
      get('time').value=fmt(5*a.time/128,2);
      describe('Rotated sampling grid','One simulated trajectory',
        span('red','● Start ')+pair(start),span('green','● At t = '+fmt(5*a.time/128)+' ')+pair(path[a.time]));
    } else if (index===1) {
      const r=a.r/100, w=taper(r), pt=[r*Math.cos(.42),r*Math.sin(.42)];
      const L=plane(left,4,disk(a.windowed,k));
      L.ring(2.85,teal,[3,3]);
      L.path([[0,0],pt],ink,1.7);
      cursor(L,...pt);
      const R=plot(right,[0,4],[0,1.1]);
      R.axes([0,1,2,3,4],[0,.25,.5,.75,1],'Radius');
      R.path([[2.85,0],[2.85,1.06]],muted,1,[3,3]);
      R.text('2.85',R.X(2.85)-5,R.Y(.5),'right');
      R.path(list(201,i=>[i/50,taper(i/50)]),teal,2.3,a.windowed?[]:[4,4]);
      if (!a.windowed) R.path([[0,1],[4,1]],blue,2);
      track(R,r,a.windowed?w:1,a.windowed?teal:blue);
      pick=[(x,y)=>{a.r=Math.min(400,Math.round(radius(x,y)*100));},x=>{a.r=Math.round(x*100);}];
      const raw=integrate(...pt)[k];
      describe((a.windowed?'Tapered ':'Original ')+label,'Weight versus radius',
        fmt(raw,3)+' × '+fmt(a.windowed?w:1,3)+' ≈ '+fmt(raw*(a.windowed?w:1),3),
        span('green','Taper weight '+fmt(w,3))+(a.windowed?'':' · disabled'));
    } else if (index===2) {
      const L=a.chord?chart(left,4,4,ticks,ticks,'Along the line, q'):plane(left,4,disk(true,k));
      const end=Math.ceil(Math.sqrt(125**2-a.s**2))-1;
      if (a.chord) {
        const profile=list(2*end+1,i=>{
          const q=(i-end)*d, z=pos(j,s,q);
          return [q,taper(radius(s,q))*integrate(...z)[k]];
        });
        for (const [q,y] of profile) L.path([[q,0],[q,y]],y<0?'#aecae6':'#e2acc4',1.65);
        L.path(profile,ink,1.6);
        get('scale').innerHTML=span('blue','Below zero')+' · '+span('red','above zero');
      } else {
        chord(L,j,s);
        for(let t=-end;t<=end;t+=8) L.dot(...pos(j,s,t*d),teal,1.8);
        get('scale').innerHTML='−3 <i></i> +3';
      }
      get('foot').textContent=a.chord?'Each sample contributes its signed height times 0.032. Areas above zero add to the integral and areas below zero subtract from it. Move the offset s to compare different lines.':stages[2][4];
      const R=chart(right,4,11,ticks,[-10,-5,0,5,10]);
      R.path(series(offsets,p[k]),teal,2.3);
      track(R,s,p[k][125+a.s],teal);
      pick=[a.chord?null:(x,y)=>toOffset(x*ux+y*uy),toOffset];
      describe((a.chord?'Along one line · ':'Tapered ')+label,'Line integral P(s)',
        span('green',(2*end+1)+' samples')+' · spacing 0.032',
        'P('+fmt(s,3)+') = '+span('green',fmt(p[k][125+a.s],4)));
    } else if (index===3) {
      const L=a.kernel?plot(left,[-7.5,7.5],[-.8,1.8]):chart(left,4,11,ticks,[-10,-5,0,5,10]);
      const R=chart(right,4,.4,ticks,[-.4,-.2,0,.2,.4]);
      if (a.kernel) {
        L.axes([-6,-4,-2,0,2,4,6],[-.5,0,.5,1,1.5],'Sample offset n');
        for (let n=-7;n<=7;n++) {
          const weight=n===0?Math.PI/2:n%2?-2/(Math.PI*n*n):0;
          const color=weight<0?rose:weight>0?teal:muted;
          L.path([[n,0],[n,weight]],color,2.5);
          L.dot(n,weight,color,3.6);
        }
      } else {
        L.path(series(offsets,p[k]),teal,2.3);
        track(L,s,p[k][125+a.s],teal);
      }
      R.path(series(offsets,g[k]),blue,2.3);
      track(R,s,g[k][125+a.s],blue);
      pick=[a.kernel?null:toOffset,toOffset];
      describe(a.kernel?'Central filter weights':'Line integral P(s)','Filtered ridge g(s)',
        a.kernel?'Nearest 15 weights before scaling':span('green','P('+fmt(s,3)+') = '+fmt(p[k][125+a.s],4)),
        span('blue','g('+fmt(s,3)+') = '+fmt(g[k][125+a.s],4)));
    }
    else if (index===4) {
      const L=chart(left,A,.4,domain,[-.4,-.2,0,.2,.4]);
      const values=(a.corrected?row.values:row.raw)[k];
      const xs=[-A,...offsets.filter(x=>Math.abs(x)<A),A];
      const ridge=xs.map(x=>interpolate(offsets,g[k],x));
      const error=v=>xs.map((x,i)=>1000*(interpolate(knots,v,x)-ridge[i]));
      const err=error(values), before=error(row.raw[k]), after=error(row.values[k]);
      const peak=Math.max(...before.map(Math.abs),...after.map(Math.abs));
      const bound=Math.max(2,Math.ceil(peak/2)*2);
      const R=a.density?plot(right,[-A,A],[0,1.08]):chart(right,A,bound,domain,[-bound,-bound/2,0,bound/2,bound]);
      L.path(series(xs,ridge),blue,3.3);
      L.path(series(knots,values),rose,1.45);
      for(let i=0;i<knots.length;i++) L.dot(knots[i],values[i],rose,3.1);
      get('foot').textContent=a.density?'Higher density means shorter segments. Astra combined the curvature of both outputs with the likelihood of each offset, then placed the knots at equal intervals of accumulated density.':stages[4][4];
      if (a.density) {
        // Reconstruct the constructor's half-grid density using both outputs.
        const half=list(301,i=>A*i/300);
        const bend=offsets.slice(1,-1).map((_,i)=>Math.hypot(...g.map(y=>y[i+2]-2*y[i+1]+y[i]))/(d*d));
        const short=2*Math.min(Math.abs(ux),Math.abs(uy)),long=A-short;
        const density=half.map(q=>{
          const probability=Math.min(1,(A-q)/Math.max(2*short,1e-9))/(2*long);
          const curvature=interpolate(offsets.slice(1,-1),bend,q);
          return (probability*curvature**2)**.2+.07;
        });
        const max=Math.max(...density);
        const rho=x=>interpolate(half,density,Math.abs(x))/max;
        R.axes(domain,[0,.25,.5,.75,1],'s');
        R.path(list(601,i=>[(i-300)*A/300,density[Math.abs(i-300)]/max]),teal,2.1);
        for(const t of knots) {
          R.path([[t,0],[t,rho(t)]],'#bb91a9',1,[3,3]);
          R.dot(t,rho(t),rose,3);
        }
      } else {
        R.path(series(xs,a.corrected?before:after),'#96a8bb',1.35,[4,3]);
        R.path(series(xs,err),rose,1.9);
      }
      describe('Ridge and spline',a.density?'Relative knot density':'Spline minus ridge (× 10⁻³)',
        span('blue','Ridge')+' · '+span('red',knots.length+' spline knots'),
        a.density?span('green','Density')+' · '+span('red','knot positions'):span('red',a.corrected?'Corrected':'Uncorrected')+' · dashed '+(a.corrected?'uncorrected':'corrected'));
    } else if (index===5) {
      const i=a.knot, neuron=row.first+i-1;
      const t=-weights[2*width+neuron], out=[weights[3*width+neuron],weights[4*width+neuron]];
      const L=chart(left,A,.4,domain,[-.4,-.2,0,.2,.4]);
      L.path(series(knots,row.values[k]),blue,2.2);
      L.path(series(knots,row.values[k]).slice(i-1,i+2),rose,3.4);
      L.path([[t,-.4],[t,.4]],muted,1,[3,3]);
      L.dot(t,row.values[k][i],rose,4.8);
      const R=plot(right,[-A,A],[0,Math.ceil(2*A)]);
      const ymax=R.yRange[1];
      R.axes(domain,[0,ymax/2,ymax],'s');
      R.path([[-A,0],[t,0],[A,A-t]],teal,2.5);
      R.path([[t,0],[t,ymax]],muted,1,[3,3]);
      R.dot(t,0,rose,4.5);
      const nearest=x=>{
        let h=1;
        for(let l=2;l<knots.length-1;l++) if(Math.abs(x-knots[l])<Math.abs(x-knots[h])) h=l;
        a.knot=h;
      };
      pick=[nearest,nearest];
      describe('Spline for '+label,'ReLU(s − knot)',
        span('red','Knot '+fmt(t,3))+' · slope change '+fmt(out[k],4),
        'Neuron '+(neuron+1)+' · bias '+fmt(-t,3));
      get('foot').innerHTML='This neuron reads '+span('blue',pair([ux,uy],3))+' as its input weights. Its output weights are '+
        span('red',pair(out,4))+' for position and velocity. '+stages[5][4];
    } else if (index===6) {
      const n=a.count,x=a.x/100,v=a.v/100;
      // Give early ridges enough contrast. Both plots report their own color limits.
      const displayMax=[.3,.7,1,1.4,1.6,1.6,1.7,1.7,1.7,1.8,1.9,2,2.2][n-1];
      const prediction=raster('sum'+n,2,displayMax,(x,v)=>sum(x,v,n))[k];
      const truth=raster('reference',2,2.2,reference)[k];
      const limit=[2,2,2,2,1.7,1.4,1.2,.9,.8,.7,.5,.25,.016][n-1];
      const residual=a.diff?raster('diff'+n,2,limit,(x,v)=>{
        const actual=reference(x,v), estimate=sum(x,v,n);
        return [estimate[0]-actual[0],estimate[1]-actual[1]];
      })[k]:null;
      const L=plane(left,2,prediction), R=plane(right,2,a.diff?residual:truth);
      cursor(L,x,v); cursor(R,x,v);
      const y=sum(x,v,n), ref=integrate(x,v,1000), diff=y.map((z,i)=>z-ref[i]);
      const choose=(x,v)=>{a.x=Math.round(x*100);a.v=Math.round(v*100);};
      pick=[choose,choose];
      describe(n===13?'Network '+label:n+(n===1?' ridge':' ridges')+' · '+label,
        a.diff?'Prediction error · '+label:'Reference '+label,
        (n===13?'Network ':'Partial sum ')+pair(y,3),a.diff?'Error '+pair(diff,4):'RK4 '+pair(ref,3));
      get('scale').innerHTML='Left ±'+displayMax+' <i></i> Right ±'+(a.diff?limit:2.2);
    } else {
      const L=plot(left,[.65,5.35],[0,11]), R=plot(right,[.65,5.35],[0,6]);
      L.axes([1,2,3,4,5],[0,2,4,6,8,10],'Candidate');
      R.axes([1,2,3,4,5],[0,1,2,3,4,5,6],'Candidate');
      L.path([[.65,10],[5.35,10]],rose,1.6,[4,3]);
      L.text('Threshold',L.X(.73),L.Y(10)-10,'left',rose);
      for (const [idx,[,mse,us]] of trials.entries()) {
        const i=idx+1;
        for (const [p,y] of [[L,mse*1e6],[R,us]]) {
          const color=i===4?teal:blue;
          p.path([[i,0],[i,y]],color,2.4);
          if (a.trial===i) p.dot(i,y,white,7.5,ink);
          p.dot(i,y,color,4.9);
        }
      }
      const choose=x=>{a.trial=clamp(Math.round(x),1,5);};
      pick=[choose,choose];
      const [units,mse,us]=trials[a.trial-1];
      describe('Validation MSE (× 10⁻⁶)','Median latency (µs)',
        (mse*1e6).toPrecision(3)+' × 10⁻⁶ · '+(5*units+2).toLocaleString('en-US')+' parameters',
        fmt(us,3)+' µs · '+span('green',a.trial===4?'selected':'green marks selection'));
    }
  }
  if (!single) {
    steps.forEach((el,i)=>{el.onclick=()=>setStage(i);});
    get('prev').onclick=()=>setStage(index-1);
    get('next').onclick=()=>setStage((index+1)%stages.length);
    get('reset').onclick=()=>{a=defaults();setStage(index);};
  }
  [left,right].forEach((can,i)=>{
    const choose=e=>{
      if (!pick[i]) return;
      const rect=can.getBoundingClientRect();
      stop();
      pick[i](...can._pick(e.clientX-rect.left,e.clientY-rect.top));
      adjust(); draw();
    };
    can.onpointerdown=e=>{
      if (!pick[i]) return;
      can.setPointerCapture(e.pointerId);choose(e);
    };
    can.onpointermove=e=>{if (can.hasPointerCapture(e.pointerId)) choose(e);};
  });
  setStage(index);
  const redraw=()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw);};
  new ResizeObserver(redraw).observe(get('panels'));
  document.fonts.ready.then(redraw);
}
document.querySelectorAll('figure[data-radon]').forEach((el,i)=>{
  el.dataset.instance=String(i);
  mount(el);
});
