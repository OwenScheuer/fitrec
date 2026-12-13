"""Client-side playback for both modes.

Python computes everything (real inference, measured data, labels) and hands the arrays to this
HTML page as JSON. The page only reveals those arrays progressively along a timeline: no value
shown here is generated in the browser except running sums of already-computed errors
(cumulative MAE) and the playback cursor. Streamlit reruns cannot animate smoothly, so playback
runs in the browser with requestAnimationFrame.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _plotly_js() -> str:
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


CSS = """
:root{
  --bg:#141416; --ink:#f2f2f7; --ink2:#c7c7cc; --ink3:#98989d; --ink4:#636366;
  --rule:#2a2a2d; --grid:#222225; --accent:#0a84ff;
  --hr:#ff5a52; --speed:#30d158; --grade:#ff9f0a; --vo2:#bf5af2;
}
@media (prefers-reduced-motion: reduce){ .pulse{animation:none!important} }
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased}
.wrap{padding:4px 4px 0 4px}
.readouts{display:flex;gap:40px;align-items:flex-end;padding:4px 8px 12px 8px;border-bottom:1px solid var(--rule)}
.ro .k{font-size:11px;font-weight:600;letter-spacing:.02em;color:var(--ink3);line-height:1.2;white-space:nowrap}
.ro .v{font-size:34px;font-weight:700;letter-spacing:-.022em;line-height:1.1;font-variant-numeric:tabular-nums;margin-top:4px}
.ro .v small{font-size:13px;font-weight:500;color:var(--ink3);letter-spacing:0;margin-left:4px}
.ro.accent .v{color:var(--accent)} .ro.hr .v{color:var(--hr)} .ro.speed .v{color:var(--speed)} .ro.vo2 .v{color:var(--vo2)}
.ro.dim .v{color:var(--ink2)}
.ro .sub{font-size:11px;color:var(--ink4);margin-top:4px;white-space:nowrap}
.spacer{flex:1}
.chart{width:100%}
.bar{display:flex;align-items:center;gap:12px;padding:8px 8px 4px 8px;border-top:1px solid var(--rule)}
button{appearance:none;border:1px solid #3a3a3c;background:#1f1f22;color:var(--ink);height:32px;min-width:32px;
  padding:0 14px;border-radius:16px;font:500 13px/1 inherit;font-family:inherit;cursor:pointer;
  transition:transform .18s cubic-bezier(.2,.9,.3,1),background .12s}
button:active{transform:scale(.96)}
button.primary{background:var(--ink);color:#111;border-color:var(--ink);min-width:84px}
.seg{display:inline-flex;border:1px solid #3a3a3c;border-radius:16px;padding:3px;gap:2px;height:32px;align-items:center}
.seg button{border:none;height:24px;border-radius:12px;padding:0 10px;background:transparent;color:var(--ink3);min-width:0}
.seg button.on{background:#3a3a3c;color:var(--ink)}
input[type=range]{flex:1;accent-color:var(--ink2);height:4px}
.clock{font:500 13px/1 inherit;font-family:inherit;font-variant-numeric:tabular-nums;color:var(--ink2);min-width:110px;text-align:right}
label.tog{font-size:13px;color:var(--ink3);display:flex;align-items:center;gap:6px;cursor:pointer;white-space:nowrap}
.note{font-size:11px;color:var(--ink4);padding:4px 8px 6px 8px;line-height:1.35}
.inputs{font-size:13px;color:var(--ink3);padding:10px 8px 4px 8px;line-height:1.5;font-variant-numeric:tabular-nums}
.inputs b{font-weight:600;color:var(--ink2)} .inputs .h{color:var(--hr)} .inputs .s{color:var(--speed)}
.inputs .sep{color:var(--ink4);margin:0 6px}
"""

COMMON_JS = """
const $ = id => document.getElementById(id);
const fmt = (v, d=0) => (v==null || !isFinite(v)) ? '–' : v.toFixed(d);
const COL={hr:'#ff5a52',pred:'#0a84ff',base:'#8e8e93',speed:'#30d158',grade:'#ff9f0a',vo2:'#bf5af2'};
// Panel tag (top-left): says whether this signal is a model input or the target.
function tag(text,color){ return {xref:'paper',yref:'paper',x:0,y:1,xanchor:'left',yanchor:'top',xshift:6,yshift:-2,showarrow:false,text:text,font:{size:11,color:color}}; }
const FONT = {family:'-apple-system,BlinkMacSystemFont,system-ui,sans-serif', color:'#98989d', size:12};
function baseLayout(h, ytitle, extra={}){
  return Object.assign({
    height:h, margin:{l:64,r:150,t:8,b:24}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:FONT, showlegend:false, hovermode:false,
    xaxis:{range:[0,T_END], showgrid:true, gridcolor:'#222225', zeroline:false, linecolor:'#2a2a2d', ticks:'',
           tickfont:{size:11,color:'#636366'}, fixedrange:true},
    yaxis:{title:{text:ytitle, font:{size:12,color:'#98989d'}, standoff:8}, showgrid:true, gridcolor:'#222225',
           zeroline:false, ticks:'', tickfont:{size:11,color:'#636366'}, fixedrange:true},
  }, extra);
}
const CFG = {displayModeBar:false, staticPlot:false, responsive:true};
let playing=false, t=0, speed=SPEEDS[DEFAULT_SPEED], last=null, hold=0;
function setPlaying(p){ playing=p; $('play').textContent = p ? 'Pause' : (t>=T_END ? 'Replay' : 'Play'); last=null; }
$('play').onclick = () => { if(t>=T_END){ t=0; render(true);} setPlaying(!playing); if(playing) requestAnimationFrame(tick); };
$('restart').onclick = () => { t=0; hold=0; resetEvents(); render(true); setPlaying(false); };
const seg = $('speeds');
SPEEDS.forEach((s,i) => { const b=document.createElement('button'); b.textContent=s+'×'; if(i==DEFAULT_SPEED) b.className='on';
  b.onclick=()=>{ speed=s; [...seg.children].forEach(c=>c.className=''); b.className='on'; }; seg.appendChild(b); });
$('scrub').max = T_END; $('scrub').step = T_END/1000;
$('scrub').oninput = e => { t=parseFloat(e.target.value); hold=0; render(true); };
function tick(ts){
  if(!playing) return;
  if(last!=null){
    const dt=(ts-last)/1000;
    if(hold>0){ hold-=dt; } else { t=Math.min(T_END, t+dt*speed*TIME_SCALE); }
  }
  last=ts; render(false);
  if(t>=T_END){ setPlaying(false); return; }
  requestAnimationFrame(tick);
}
function upto(arr, v){ let lo=0, hi=arr.length; while(lo<hi){ const m=(lo+hi)>>1; if(arr[m]<=v) lo=m+1; else hi=m; } return lo; }
function clock(sec){ const m=Math.floor(sec/60), s=Math.floor(sec%60); return m+':'+String(s).padStart(2,'0'); }
// Autoplay once the page and charts have loaded, unless the viewer has already pressed or scrubbed.
let touched=false;
['play','restart','scrub'].forEach(id => $(id).addEventListener('pointerdown', () => { touched=true; }));
function autoplay(){ setTimeout(() => { if(!touched && !playing && t===0){ setPlaying(true); requestAnimationFrame(tick); } }, 700); }
"""


def _page(body: str, data: dict, js: str) -> str:
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style>"
            f"<script>{_plotly_js()}</script></head><body><div class='wrap'>{body}</div>"
            f"<script>const D={json.dumps(_clean(data))};{js};if(document.readyState==='complete') autoplay(); else window.addEventListener('load', autoplay);</script></body></html>")


# ------------------------------------------------------------------------------------- Mode A

HR_BODY = """
<div class="readouts">
  <div class="ro hr"><div class="k">Measured heart rate</div><div class="v" id="r_hr">–<small>bpm</small></div></div>
  <div class="ro accent"><div class="k">Personalised prediction</div><div class="v" id="r_pred">–<small>bpm</small></div></div>
  <div class="spacer"></div>
  <div class="ro dim"><div class="k">Baseline MAE so far</div><div class="v" id="r_mb">–<small>bpm</small></div>
       <div class="sub">population ridge</div></div>
  <div class="ro dim"><div class="k">Personalised MAE so far</div><div class="v" id="r_mp">–<small>bpm</small></div>
       <div class="sub">fit3 ridge + 3-MLP ensemble</div></div>
  <div class="ro"><div class="k">Error reduction</div><div class="v" id="r_red">–<small>%</small></div>
       <div class="sub">this workout only</div></div>
</div>
<div id="c_hr" class="chart"></div>
<div id="c_spd" class="chart"></div>
<div id="c_grd" class="chart"></div>
<div class="bar">
  <button id="play" class="primary">Play</button><button id="restart">Restart</button>
  <div class="seg" id="speeds"></div>
  <input type="range" id="scrub" min="0" value="0">
  <div class="clock" id="clock">0:00</div>
</div>
<div class="note" id="note"></div>
"""

HR_JS = """
const N=D.t.length;
// cumulative weighted absolute errors (weights are Exp 008's time weights; 0 where HR invalid)
const cw=new Float64Array(N+1), cb=new Float64Array(N+1), cp=new Float64Array(N+1);
for(let i=0;i<N;i++){ const w=D.w[i]||0; cw[i+1]=cw[i]+w;
  cb[i+1]=cb[i]+w*Math.abs(D.actual[i]-D.base[i]); cp[i+1]=cp[i]+w*Math.abs(D.actual[i]-D.pers[i]); }
const H_HR = D.show_grade ? 390 : 440, H_SPD = D.show_grade ? 140 : 190, H_GRD = 110;
const yr=[Math.min(...D.actual.filter(Number.isFinite), ...D.pers, ...D.base)-6, Math.max(...D.actual.filter(Number.isFinite), ...D.pers, ...D.base)+6];
const hrTag=[tag('Measured heart rate: what the models predict. This run’s HR is never a model input.','#98989d')];
function endLabel(y, text, color){ return {xref:'paper',x:1.0,xanchor:'left',xshift:8,y:y,yref:'y',text:text,showarrow:false,font:{size:12,color:color}}; }
const hrLayout = baseLayout(H_HR,'Heart rate (bpm)',{yaxis:Object.assign(baseLayout(0,'Heart rate (bpm)').yaxis,{range:yr}), annotations:hrTag});
Plotly.newPlot('c_hr',[
  {x:[],y:[],mode:'lines',line:{color:COL.base,width:1.6,dash:'dash'},name:'base'},
  {x:[],y:[],mode:'lines',line:{color:COL.pred,width:2.4},name:'pers'},
  {x:[],y:[],mode:'lines',line:{color:COL.hr,width:2},name:'actual',connectgaps:false},
],hrLayout,CFG);
const spdLayout = baseLayout(H_SPD,'Speed (km/h)');
spdLayout.annotations=[tag('Model input: GPS speed, 30 s smoothing',COL.speed)];
Plotly.newPlot('c_spd',[{x:[],y:[],mode:'lines',line:{color:COL.speed,width:1.8},fill:'tozeroy',fillcolor:'rgba(48,209,88,0.08)'}],
  Object.assign(spdLayout,{yaxis:Object.assign(spdLayout.yaxis,{range:[0,Math.max(...D.speed.filter(Number.isFinite))*1.35]})}),CFG);
if(D.show_grade){
  const g=D.grade.filter(Number.isFinite), m=Math.max(2,...g.map(Math.abs))*1.15;
  const gl=baseLayout(H_GRD,'Grade (%)'); gl.yaxis.range=[-m,m];
  gl.annotations=[tag('Model input: grade, 60 s smoothing',COL.grade)];
  gl.xaxis.title={text:'Elapsed time (min)',font:{size:12,color:'#98989d'}}; gl.margin.b=40;
  Plotly.newPlot('c_grd',[{x:[],y:[],mode:'lines',line:{color:COL.grade,width:1.4},fill:'tozeroy',fillcolor:'rgba(255,159,10,0.12)'}],gl,CFG);
} else {
  Plotly.relayout('c_spd',{'xaxis.title':{text:'Elapsed time (min)',font:{size:12,color:'#98989d'}},'margin.b':40});
}
$('note').innerHTML = D.note;
let lastN=-1;
function resetEvents(){}
function render(force){
  const n=upto(D.t,t);
  if(n!==lastN || force){
    const xs=D.t.slice(0,n);
    Plotly.restyle('c_hr',{x:[xs,xs,xs],y:[D.base.slice(0,n),D.pers.slice(0,n),D.actual.slice(0,n)]},[0,1,2]);
    const cur=[{type:'line',xref:'x',yref:'paper',x0:t,x1:t,y0:0,y1:1,line:{color:'#48484a',width:1}}];
    const ann = n>0 ? [endLabel(D.actual[n-1],'Measured','#ff5a52'), endLabel(D.pers[n-1],'Personalised','#0a84ff'),
                       endLabel(D.base[n-1],'Population baseline','#8e8e93')] : [];
    // nudge labels apart so they never overlap
    ann.sort((a,b)=>a.y-b.y); const gap=(yr[1]-yr[0])*0.06; for(let i=1;i<ann.length;i++) if(ann[i].y-ann[i-1].y<gap) ann[i].y=ann[i-1].y+gap;
    Plotly.relayout('c_hr',{shapes:cur,annotations:hrTag.concat(ann)});
    Plotly.restyle('c_spd',{x:[xs],y:[D.speed.slice(0,n)]},[0]);
    Plotly.relayout('c_spd',{shapes:cur});
    if(D.show_grade){ Plotly.restyle('c_grd',{x:[xs],y:[D.grade.slice(0,n)]},[0]); Plotly.relayout('c_grd',{shapes:cur}); }
    if(n>0){
      $('r_hr').innerHTML=fmt(D.actual[n-1])+'<small>bpm</small>'; $('r_pred').innerHTML=fmt(D.pers[n-1])+'<small>bpm</small>';
      const mb=cw[n]>0?cb[n]/cw[n]:NaN, mp=cw[n]>0?cp[n]/cw[n]:NaN;
      $('r_mb').innerHTML=fmt(mb,1)+'<small>bpm</small>'; $('r_mp').innerHTML=fmt(mp,1)+'<small>bpm</small>';
      $('r_red').innerHTML=(Number.isFinite(mb)&&mb>0?fmt(100*(mb-mp)/mb,0):'–')+'<small>%</small>';
    } else { ['r_hr','r_pred','r_mb','r_mp'].forEach(k=>$(k).innerHTML='–<small>bpm</small>'); $('r_red').innerHTML='–<small>%</small>'; }
    lastN=n;
  }
  $('scrub').value=t; $('clock').textContent=clock(t*60)+' / '+clock(T_END*60);
}
render(true);
"""


def hr_page(r: dict, show_grade: bool, note: str) -> str:
    data = {"t": r["elapsed_min"], "w": r["weight"], "actual": r["actual"], "base": r["baseline"],
            "pers": r["personalised"], "speed": r["speed_kmh"], "grade": r["grade_pct"],
            "show_grade": show_grade, "note": note}
    t_end = float(np.max(r["elapsed_min"]))
    consts = (f"const T_END={t_end:.4f};const SPEEDS=[15,30,60,120];const DEFAULT_SPEED=2;"
              f"const TIME_SCALE={1/60:.8f};")  # playback speed is real seconds -> minutes on the axis
    return _page(HR_BODY, data, consts + COMMON_JS + HR_JS)


# ------------------------------------------------------------------------------------- Mode B

VO2_BODY = """
<div class="readouts">
  <div class="ro hr"><div class="k">Heart rate</div><div class="v" id="r_hr">–<small>bpm</small></div></div>
  <div class="ro speed"><div class="k">Treadmill speed</div><div class="v" id="r_spd">–<small>km/h</small></div></div>
  <div class="ro vo2"><div class="k">Oxygen uptake now</div><div class="v" id="r_vo2">–<small>mL/kg/min</small></div>
       <div class="sub">10-breath mean, measured</div></div>
  <div class="spacer"></div>
  <div class="ro accent"><div class="k">Predicted VO₂peak</div><div class="v" id="r_pred">–<small>mL/kg/min</small></div>
       <div class="sub" id="r_pred_sub">waiting for the input window to close</div></div>
  <div class="ro vo2"><div class="k">Measured VO₂peak</div><div class="v" id="r_lab">–<small>mL/kg/min</small></div>
       <div class="sub" id="r_lab_sub">known only at the end</div></div>
  <div class="ro dim"><div class="k">Absolute error</div><div class="v" id="r_err">–<small>mL/kg/min</small></div>
       <div class="sub">this participant only</div></div>
</div>
<div class="inputs" id="inputs"></div>
<div id="c_hr" class="chart"></div>
<div id="c_spd" class="chart"></div>
<div id="c_vo2" class="chart"></div>
<div class="bar">
  <button id="play" class="primary">Play</button><button id="restart">Restart</button>
  <div class="seg" id="speeds"></div>
  <input type="range" id="scrub" min="0" value="0">
  <div class="clock" id="clock">0:00</div>
  <label class="tog"><input type="checkbox" id="e11"> Exp 011 shorter windows (exploratory)</label>
  <label class="tog"><input type="checkbox" id="hrpk"> HR peak</label>
</div>
<div class="note" id="note"></div>
"""

VO2_JS = """
const C=D.cutoff/60, L0=D.label_start/60, L1=D.label_end/60;
const tm=D.t.map(s=>s/60);
const hrv=D.hr.filter(Number.isFinite), vv=D.vo2_mean.filter(Number.isFinite);
const vmax=Math.max(...vv, D.pred, D.label, ...D.e11.map(p=>p.pred))*1.12;
const after = (ref)=>({type:'rect',xref:'x',x0:C,x1:T_END,yref:'paper',y0:0,y1:1,fillcolor:'rgba(255,255,255,0.03)',line:{width:0},layer:'below'});
const cutLine = {type:'line',xref:'x',x0:C,x1:C,yref:'paper',y0:0,y1:1,line:{color:'#8e8e93',width:1.2,dash:'dot'}};
const lay1=baseLayout(230,'Heart rate (bpm)'); lay1.xaxis.showticklabels=false; lay1.margin.b=8; lay1.yaxis.range=[Math.min(...hrv)-8, Math.max(...hrv)+8];
const lay2=baseLayout(140,'Speed (km/h)'); lay2.xaxis.showticklabels=false; lay2.margin.b=8; lay2.yaxis.range=[0, Math.max(...D.speed.filter(Number.isFinite))*1.35];
const lay3=baseLayout(260,'VO₂ (mL/kg/min)'); lay3.yaxis.range=[0,vmax];
lay3.xaxis.title={text:'Test time (min)',font:{size:12,color:'#98989d'}}; lay3.margin.b=40;
Plotly.newPlot('c_hr',[{x:[],y:[],mode:'lines',line:{color:COL.hr,width:1.8}},
  {x:[],y:[],mode:'markers',marker:{size:10,color:'rgba(0,0,0,0)',line:{color:COL.hr,width:1.5}}},
  {x:[],y:[],mode:'markers',marker:{size:7,color:'rgba(0,0,0,0)',line:{color:'#f2f2f7',width:1.4}}},
  {x:[],y:[],mode:'markers',marker:{size:3,color:COL.hr}}],lay1,CFG);
Plotly.newPlot('c_spd',[{x:[],y:[],mode:'lines',line:{color:COL.speed,width:1.8,shape:'hv'},fill:'tozeroy',fillcolor:'rgba(48,209,88,0.08)'},
  {x:[],y:[],mode:'markers',marker:{size:7,color:'rgba(0,0,0,0)',line:{color:'#f2f2f7',width:1.4}}}],lay2,CFG);
Plotly.newPlot('c_vo2',[
  {x:[],y:[],mode:'markers',marker:{size:3,color:'rgba(191,90,242,0.30)'}},
  {x:[],y:[],mode:'lines',line:{color:COL.vo2,width:2}},
  {x:[],y:[],mode:'markers+text',marker:{size:8,color:'rgba(0,0,0,0)',line:{color:'#8e8e93',width:1.4}},
   text:[],textposition:'bottom center',textfont:{size:10,color:'#8e8e93'}},
],lay3,CFG);
$('note').innerHTML=D.note;
let lastN=-1, announced=false;
const F=D.f, S=D.src, sm=v=>v/60;
function inputsLine(past){
  const q = v => past ? v : '<span style="color:#636366">…</span>';
  return '<b>Model inputs</b><span class="sep">·</span>'
    + 'Age '+fmt(F.age)+', '+(F.sex_female?'female':'male')+', '+fmt(F.weight)+' kg, '+fmt(F.height)+' cm'
    + '<span class="sep">·</span><span class="h" title="Median HR of the first 10 breaths (ringed)">Starting HR '+q(fmt(F.hr_start)+' bpm')+'</span>'
    + '<span class="sep">·</span><span class="h" title="Slope of HR on speed over running breaths (at least 6.5 km/h) before the cutoff">HR rise per km/h '+q(fmt(F.hr_slope,1)+' bpm')+'</span>'
    + '<span class="sep">·</span><span class="s" title="Median speed of the last 10 breaths before the cutoff (ringed)">Speed at cutoff '+q(fmt(F.speed_at_cutoff,1)+' km/h')+'</span>'
    + '<span class="sep">·</span><span class="s">Protocol '+q(F.protocol_ramp?'ramp':'step')+'</span>'
    + (past ? '' : '<span style="color:#636366"> · measured when HR reaches 85% of age-predicted max</span>');
}
function resetEvents(){ announced=false; }
$('e11').onchange=()=>render(true); $('hrpk').onchange=()=>render(true);
function label(x,y,text,color,opts={}){ return Object.assign({xref:'x',yref:'y',x:x,y:y,text:text,showarrow:false,font:{size:12,color:color}},opts); }
function render(force){
  const n=upto(D.t,t*60), past=t>=C, done=t>=T_END-1e-9;
  if(past && !announced && playing){ hold=2.5; announced=true; }
  if(!past) announced=false;
  const xs=tm.slice(0,n);
  const cur={type:'line',xref:'x',yref:'paper',x0:t,x1:t,y0:0,y1:1,line:{color:'#48484a',width:1}};
  const common=[cutLine, cur].concat(past?[after()]:[]);
  const thr={type:'line',xref:'x',x0:0,x1:T_END,yref:'y',y0:D.hr_thr,y1:D.hr_thr,line:{color:'#636366',width:1,dash:'dash'}};
  const pk = done && $('hrpk').checked;
  const t_hs = S.hr_start_t.length ? (S.hr_start_t[0]+S.hr_start_t[S.hr_start_t.length-1])/2/60 : 0;
  Plotly.restyle('c_hr',{x:[xs,pk?[D.hr_peak_t/60]:[],past?[t_hs]:[],[]],
                         y:[D.hr.slice(0,n),pk?[D.hr_peak]:[],past?[F.hr_start]:[],[]]},[0,1,2,3]);
  const a1=[label(T_END,D.hr_thr,'85% max HR','#8e8e93',{xanchor:'left',xshift:8}),
            label(C,1,'Model input ends','#c7c7cc',{yref:'paper',xanchor:'right',xshift:-6,yanchor:'top'})];
  if(past) a1.push(label(t_hs,F.hr_start,fmt(F.hr_start),'#f2f2f7',{yshift:14}));
  if(pk) a1.push(label(D.hr_peak_t/60,D.hr_peak,'HR peak '+fmt(D.hr_peak),COL.hr,{yshift:16}));
  Plotly.relayout('c_hr',{shapes:common.concat([thr]),annotations:a1});
  Plotly.restyle('c_spd',{x:[xs,past?[C]:[]],y:[D.speed.slice(0,n),past?[F.speed_at_cutoff]:[]]},[0,1]);
  const a2 = past ? [label(C,F.speed_at_cutoff,fmt(F.speed_at_cutoff,1),'#f2f2f7',{xanchor:'right',xshift:-8,yshift:10})] : [];
  Plotly.relayout('c_spd',{shapes:common,annotations:a2});
  // VO2: breaths and the 10-breath mean, revealed progressively (measured; never a model input)
  const e = $('e11').checked ? D.e11.filter(p=>p.t/60<=t) : [];
  Plotly.restyle('c_vo2',{x:[xs,xs,e.map(p=>p.t/60)],y:[D.vo2.slice(0,n),D.vo2_mean.slice(0,n),e.map(p=>p.pred)],
     text:[null,null,e.map(p=>p.budget)]},[0,1,2]);
  const s3=common.slice(), a3=[tag('Measured, never a model input',COL.vo2)];
  if(past){
    s3.push({type:'line',xref:'x',x0:0,x1:T_END,yref:'y',y0:D.pred,y1:D.pred,line:{color:'#0a84ff',width:2,dash:'dash'}});
    a3.push(label(T_END,D.pred,'Predicted VO₂peak '+fmt(D.pred,1),'#0a84ff',{xanchor:'left',xshift:8}));
  }
  if(done){
    s3.push({type:'rect',xref:'x',x0:L0,x1:L1,yref:'paper',y0:0,y1:1,fillcolor:'rgba(191,90,242,0.16)',line:{width:0}});
    s3.push({type:'line',xref:'x',x0:0,x1:T_END,yref:'y',y0:D.label,y1:D.label,line:{color:COL.vo2,width:1.4}});
    a3.push(label(T_END,D.label,'Measured VO₂peak '+fmt(D.label,1),COL.vo2,{xanchor:'left',xshift:8,
        yshift: Math.abs(D.label-D.pred)<vmax*0.06 ? (D.label>D.pred?12:-12) : 0}));
    a3.push(label((L0+L1)/2,1,'Highest 10-breath mean','#c7c7cc',{yref:'paper',yanchor:'top'}));
  }
  Plotly.relayout('c_vo2',{shapes:s3,annotations:a3});
  if(n>0){
    $('r_hr').innerHTML=fmt(D.hr[n-1])+'<small>bpm</small>'; $('r_spd').innerHTML=fmt(D.speed[n-1],1)+'<small>km/h</small>';
    $('r_vo2').innerHTML=fmt(D.vo2_mean[n-1],1)+'<small>mL/kg/min</small>';
  }
  $('r_pred').innerHTML=(past?fmt(D.pred,1):'–')+'<small>mL/kg/min</small>';
  $('r_pred_sub').textContent = past ? 'from '+D.input_desc : 'waiting for the input window to close';
  $('r_lab').innerHTML=(done?fmt(D.label,1):'–')+'<small>mL/kg/min</small>';
  $('r_lab_sub').textContent = done ? 'highest 10-breath mean, exercise phase' : 'known only at the end';
  $('r_err').innerHTML=(done?fmt(Math.abs(D.pred-D.label),1):'–')+'<small>mL/kg/min</small>';
  $('inputs').innerHTML = inputsLine(past);
  $('scrub').value=t; $('clock').textContent=clock(t*60)+' / '+clock(T_END*60);
}
render(true);
"""


def vo2_page(rec: dict, pred: dict, e11: list[dict], note: str) -> str:
    import pandas as pd
    vo2 = pd.Series(rec["vo2_rel"])
    # 10 consecutive valid breaths, the label's own definition (display smoothing only).
    vo2_mean = vo2.dropna().rolling(10, min_periods=10).mean().reindex(vo2.index).ffill()
    t0 = float(rec["time_s"][0])
    data = {"t": rec["time_s"] - t0, "hr": rec["hr"], "speed": rec["speed"], "vo2": rec["vo2_rel"],
            "vo2_mean": vo2_mean.to_numpy(), "cutoff": pred["cutoff_time"] - t0, "pred": pred["pred"],
            "label": rec["label"], "label_start": rec["label_start_s"] - t0, "label_end": rec["label_end_s"] - t0,
            "hr_peak": rec["hr_peak"], "hr_peak_t": rec["hr_peak_s"] - t0, "hr_thr": pred["hr_threshold"],
            "e11": [{**p, "t": p["t"] - t0, "budget": "full" if p["budget"] == "full" else p["budget"].replace("s", " s")}
                    for p in e11],
            "f": pred["features"],
            "src": {**{k: (v - t0 if k.endswith("_t") else v) for k, v in pred["sources"].items()}},
            "input_desc": f"8 numbers, window of {pred['breaths_used']} breaths to {int((pred['cutoff_time'] - t0) // 60)}:"
                          f"{int((pred['cutoff_time'] - t0) % 60):02d}",
            "note": note}
    t_end = float((rec["time_s"][-1] - t0) / 60)
    consts = (f"const T_END={t_end:.4f};const SPEEDS=[5,10,20,40];const DEFAULT_SPEED=2;"
              f"const TIME_SCALE={1/60:.8f};")
    return _page(VO2_BODY, data, consts + COMMON_JS + VO2_JS)
