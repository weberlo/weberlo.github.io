const root = document.getElementById('breakpoint-shift');
const slider = root.querySelector('input');
const charts = Array.from(root.querySelectorAll('svg.bs-chart'));
const field = key => root.querySelector('[data-' + key + ']');
const baseline = 1 / 30;
// On either half, integrate (t - t² - shift)² over t in [0,1].
const errorMean = shift => 1 / 180 + (shift - 1 / 6) ** 2;
const number = n => n.toFixed(5);
const sample = Array.from({length:321}, (_,i) => i / 160 - 1);
let cursors = [], probe = null;
function add(parent, tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [key,val] of Object.entries(attrs)) el.setAttribute(key,val);
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}
function panel(svg,d) {
  const width = svg.getBoundingClientRect().width;
  const compact = width < 245;
  const left = compact ? 29 : 38, right = width - (compact ? 8 : 12);
  const top = 15, bottom = top + Math.max(142,Math.min(242,Math.round(width * 0.67)));
  const errTop = bottom + 43, errBottom = errTop + (compact ? 70 : 88);
  const x = t => left + (t+1)*(right-left)/2;
  const y = v => bottom - (v+0.4)*(bottom-top)/1.4;
  const z = v => errBottom - v*(errBottom-errTop)/0.12;
  const fit = t => Math.abs(t)-d;
  const squared = t => (fit(t)-t*t)**2;
  svg.replaceChildren();
  svg.setAttribute('height',errBottom+42);
  const line = (x1,y1,x2,y2,stroke,extra={}) => add(svg,'line',{x1,y1,x2,y2,stroke,...extra});
  const text = (px,py,s,anchor='middle',opts={}) => add(svg,'text',{x:px,y:py,
    'font-size':compact?11:12,fill:'var(--bs-muted)','text-anchor':anchor,...opts},s);
  const path = (d,attrs) => add(svg,'path',{d,fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...attrs});
  const curve = fn => sample.map((t,j)=>(j?'L':'M')+x(t).toFixed(2)+' '+fn(t).toFixed(2)).join(' ');
  const ticks = compact ? [-1,0,1] : [-1,-.5,0,.5,1];
  for (const t of ticks) {
    line(x(t),top,x(t),bottom,'var(--bs-grid)');
    line(x(t),errTop,x(t),errBottom,'var(--bs-grid)');
    text(x(t),errBottom+16,String(t).replace('-','−'));
  }
  for (const v of (compact ? [-.4,0,.5,1] : [-.4,-.2,0,.2,.4,.6,.8,1])) {
    line(left,y(v),right,y(v),v===0?'var(--bs-axis)':'var(--bs-grid)');
    text(left-6,y(v)+4,String(v).replace('-','−'),'end');
  }
  for (const v of [0,0.06,0.12]) {
    line(left,z(v),right,z(v),v===0?'var(--bs-axis)':'var(--bs-grid)');
    text(left-6,z(v)+4,String(v),'end');
  }
  const selectedInput = text((left+right)/2,errBottom+36,'Input s');
  const errLabel = text(left,bottom+27,'Squared Error','start',{'font-weight':500});
  const errValue = text(right,bottom+27,'','end',{'font-weight':500});
  const actual = 'var(--bs-curve)', approx = 'var(--bs-line)', bg='white';
  path(curve(t=>y(t*t)),{stroke:actual,'stroke-width':2.3});
  path('M'+left+' '+y(fit(-1))+'L'+x(0)+' '+y(fit(0))+'L'+right+' '+y(fit(1)),
    {stroke:approx,'stroke-width':2.6});
  for(const t of [-1,0,1]){
    const u=x(t),a=y(t*t),b=y(fit(t));
    line(u,a,u,b,'var(--bs-muted)',{'stroke-width':1.4,'stroke-dasharray':'3 2'});
    add(svg,'circle',{cx:u,cy:b,r:4.6,stroke:approx,'stroke-width':2,fill:bg});
    add(svg,'circle',{cx:u,cy:a,r:2.9,fill:actual});
  }
  const ePath = curve(t=>z(squared(t)));
  path(ePath+'L'+right+' '+errBottom+'L'+left+' '+errBottom+'Z',{fill:approx,'fill-opacity':0.23});
  path(ePath,{stroke:approx,'stroke-width':2});
  const cursor = add(svg,'g',{'pointer-events':'none'});
  return {
    at(clientX) {
      const t=(clientX-svg.getBoundingClientRect().left-left)*2/(right-left)-1;
      return Math.max(-1,Math.min(1,Math.round(t*100)/100));
    },
    show(t){
      cursor.replaceChildren();
      selectedInput.textContent = t===null ? 'Input s' : 's = '+t.toFixed(2).replace('-','−');
      errLabel.textContent = compact && t!==null ? 'Error²' : 'Squared Error';
      errValue.textContent = t===null ? '' : number(squared(t));
      if(t===null) return;
      const px=x(t);
      for (const [start,end] of [[top,bottom],[errTop,errBottom]]) {
        add(cursor,'line',{x1:px,x2:px,y1:start,y2:end,stroke:'var(--bs-axis)','stroke-width':1.2});
      }
      add(cursor,'line',{x1:px,x2:px,y1:y(t*t),y2:y(fit(t)),stroke:approx,'stroke-width':2,'stroke-dasharray':'3 2'});
      for (const [py,color] of [[y(t*t),actual],[y(fit(t)),approx],[z(squared(t)),approx]]) {
        add(cursor,'circle',{cx:px,cy:py,r:3.8,fill:color,stroke:bg,'stroke-width':1.3});
      }
    }
  };
}
function updateProbe(t){
  probe=t;
  for(const cursor of cursors) cursor.show(t);
}
function draw(){
  const amount=slider.valueAsNumber;
  const d=amount/600, mse=errorMean(d);
  const improvement=100*(1-mse/baseline);
  const delta=amount===100?'1/6 (0.1667)':amount===200?'1/3 (0.3333)':d.toFixed(4);
  const comparison=amount===0 || amount===200?'Equal MSE':improvement.toFixed(1)+'% Lower MSE';
  field('base').textContent=number(baseline);
  field('mse').textContent=number(mse);
  field('delta').textContent=delta;
  field('gain').textContent=comparison;
  slider.setAttribute('aria-valuetext',delta+' downward'+(amount===100?', minimum mean squared error':''));
  const summary='Shifted down by '+d.toFixed(4)+'. Mean squared error '+number(mse)+'. '+comparison+' compared with interpolation.';
  charts[0].setAttribute('aria-label','Two segments through the target at inputs minus one, zero and one. Mean squared error '+number(baseline)+'.');
  charts[1].setAttribute('aria-label',summary);
  if (charts[0].getBoundingClientRect().width < 60) return;
  cursors=[panel(charts[0],0),panel(charts[1],d)];
  updateProbe(probe);
}
charts.forEach((svg,i)=>{
  const inspect=event=>{if(cursors[i]) updateProbe(cursors[i].at(event.clientX))};
  svg.addEventListener('pointermove',inspect);
  svg.addEventListener('pointerdown',inspect);
  svg.addEventListener('pointerleave', event => {
    if (event.pointerType !== 'touch') updateProbe(null);
  });
});
slider.addEventListener('input',draw);
root.querySelector('[data-explorer]').hidden = false;
draw();
new ResizeObserver(draw).observe(root);
