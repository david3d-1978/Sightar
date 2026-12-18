"""Offline delivery and playback-buffer inspector for bench_stream.py JSON."""

import csv
import json
from pathlib import Path
import sys

TEMPLATE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>384 · 音视频交付</title>
<style>
body{margin:auto;max-width:1100px;padding:4vw;background:#0d1724;color:#edf4f8;font:16px/1.6 'Microsoft YaHei',sans-serif}
small,p{color:#a4bed0}header,section{display:flex;flex-wrap:wrap;gap:24px;align-items:center;justify-content:space-between}
h1,h3{margin:12px 0}b{font-size:28px;display:block;font-variant-numeric:tabular-nums}
section,article{padding:18px;background:#152538;border-radius:12px;margin:16px 0}
select,input{font:inherit;color:inherit;background:#173754;accent-color:#42dbc4;padding:4px;border-radius:6px}
#slider{width:100%;padding:0}svg{display:block;width:100%;touch-action:none}text{fill:#adc5da;font:13px sans-serif}
#pick{font:16px/1.7 monospace;color:#74e8d6}strong{color:#ffbf71}
</style>
<header><div><small>RTX 5090　/　384 × 640　/　INT8</small><h1>音视频交付与显存</h1></div><select id="sel"></select></header>
<section id="summary"></section>
<article><h3>交付间隔达标情况</h3><p id="schedule"></p>
<div id="targets"></div>
<small>按每块 17 帧计算，排除首次准备。整段 FPS 另计准备和收尾。</small></article>
<label>播放起点（请求后秒数） <input type=number id="delay" min="0" value="2" step="0.1"></label>
<p id="play"></p>
<article><h3>每块交付间隔 · 毫秒</h3><small>橙线为 24 FPS 的 708.3 ms 预算，蓝线为 27 FPS 的 629.6 ms 预算。首块为上下文准备，单独计时。</small>
<svg viewBox="0 0 1000 215" id="timing"></svg>
<div id="prof" hidden><h3>DiT 每块 GPU 耗时 · 毫秒</h3>
<small id="detail"></small>
<svg viewBox="0 0 1000 180" id="dit"></svg></div>
<div id="dec" hidden><h3>解码与交付 · 毫秒</h3>
<small id="parts"></small><svg viewBox="0 0 1000 180" id="decplot"></svg></div>
<h3>PyTorch 显存 · GB</h3><small>绿色为交付时分配量，橙色为本块峰值，蓝色为保留量。</small>
<svg viewBox="0 0 1000 180" id="memory"></svg>
<input type=range id="slider" min="0" value="1"><div id="pick"></div></article>
<p>移动鼠标或拖动滑块查看单块。按已交付的视频帧数和音频样本数中较短的一轨计算播放余量。起播估算只适用于这条记录，未计网络和播放器开销。</p>
<script>
const sets=DATASET;
const el=id=>document.getElementById(id);
const fmt=(x,n=2)=>x.toFixed(n);
let rows;
for(let [name,d] of Object.entries(sets)){
 const st={serial:'串行',video:'视频并行',audio:'音频并行'}[d.summary?.stage];
 el('sel').add(new Option(name+' · '+(st||'历史记录')+' · '+fmt(d.frames/d.wall)+' fps',name));
}
function render(){
 const d=sets[el('sel').value];rows=d.rows;
 const intervals=rows.slice(1).map(r=>r.dt*1000).sort((a,b)=>a-b);
 const safe=Math.max(...rows.slice(1).map((r,i)=>r.t-rows[i].ready));
 const p=.95*(intervals.length-1), lo=Math.floor(p);
 const p95=intervals[lo]+(p-lo)*(intervals[Math.ceil(p)]-intervals[lo]);
 const cards=[['整段 FPS',fmt(d.frames/d.wall)],['P95 间隔',fmt(p95,1)+' ms'],['峰值显存',fmt(Math.max(...rows.map(r=>r.peak)))+' GB'],['最早连续起播',fmt(safe)+' s']];
 el('summary').innerHTML=cards.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('');
 const schedule={serial:'串行',video:'视频与 Clean KV 并行',audio:'音频与 Clean KV 并行'};
 el('schedule').textContent=d.summary?.showcase_kv?'末步 KV 复用，sink 0，音视频并行解码':'调度方式　'+(d.summary?.stage?schedule[d.summary.stage]:(d.summary?.parallel?'双解码器并行':'串行'));
 el('targets').innerHTML=[24,25,26,27,28].map(fps=>{
   const budget=17000/fps, pass=intervals.filter(t=>t<=budget).length;
   return '<div style="display:grid;grid-template-columns:72px 1fr 85px 85px;align-items:center;gap:8px"><span>'+fps+' fps</span><div style="height:9px;background:#30465b"><div style="height:100%;background:#42dbc4;width:'+100*pass/intervals.length+'%"></div></div><span>'+pass+' / '+intervals.length+'</span><span>'+fmt(budget,1)+' ms</span></div>';
 }).join('');
 el('slider').max=rows.length-1;

 const shortage=Math.max(0,safe-Number(el('delay').value));
 el('play').innerHTML=d.frames+' 帧 · '+rows.length+' 块 · 首次音视频就绪 '+fmt(rows.find(r=>r.ready>0).t)+' 秒 · '+(shortage>0?'<strong>最少还需缓冲 '+fmt(shortage)+' 秒</strong>':'本次记录可连续播放');
 function plot(id,series,lines,h,lo,hi){
  const svg=el(id),x=i=>65+917*i/(rows.length-1),y=v=>12+(hi-v)*(h-44)/(hi-lo);
  let s='';
  for(let k=0;k<=4;k++){
    let v=lo+(hi-lo)*k/4;
    s+='<path d="M65 '+y(v)+' H982" stroke="#30465b"/><text x="2" y="'+(y(v)+4)+'">'+fmt(v,id==='timing'?0:2)+'</text>';
    let i=Math.round(k*(rows.length-1)/4);
    s+='<text x="'+(x(i)-7)+'" y="'+(h-6)+'">'+i+'</text>';
  }
  for(const [v,col] of lines)s+='<path d="M65 '+y(v)+' H982" stroke="'+col+'" stroke-dasharray="5 4"/>';
  for(const [f,col] of series){
    const points=rows.map((r,i)=>x(i)+','+y(f(r))).slice(id==='timing'?1:0);
    s+='<polyline points="'+points.join(' ')+'" stroke="'+col+'" fill="none" stroke-width="2"/>';
  }
  svg.innerHTML=s+'<path class="cursor" stroke="white" opacity=".7"/>';
  svg.onpointermove=e=>{let r=svg.getBoundingClientRect();el('slider').value=Math.round(((e.clientX-r.left)/r.width*1000-65)/917*(rows.length-1));pick()};
 }
 plot('timing',[[r=>1000*r.dt,'#42dbc4']],[[17000/24,'#ffb25a'],[17000/27,'#5abaff']],215,Math.min(580,intervals[0]-15),Math.max(740,intervals.at(-1)+15));
 el('prof').hidden=rows[0].clean_ms===undefined;
 if(!el('prof').hidden){
   const regular=rows.slice(8,-1);
   const mean=k=>fmt(regular.reduce((s,r)=>s+r[k],0)/regular.length,1);
   const mode=d.summary?.stage||'serial';
   el('detail').textContent='绿色为四步去噪，橙色为 Clean KV。'+(regular.length?'从第 9 块至倒数第 2 块平均为 '+mean('denoise_ms')+' 和 '+mean('clean_ms')+' ms。':'')+'最后一块无需写回。'+(mode==='serial'?'':(mode==='video'?'视频':'音频')+'解码与 Clean KV 并行，两项计时有重叠。');
   if(d.summary?.showcase_kv) el('detail').textContent='四步去噪，复用末步 KV，省去独立 Clean KV。';
   plot('dit',[[r=>r.denoise_ms,'#42dbc4'],[r=>r.clean_ms,'#ffb25a']],[],180,0,Math.max(...rows.map(r=>Math.max(r.denoise_ms,r.clean_ms)))+15);
 }else el('dit').innerHTML='';
 el('dec').hidden=rows[0].fast_ms===undefined && rows[0].sol24_ms===undefined;
 if(!el('dec').hidden){
   const regular=rows.slice(8,-1);
   const parts=[['FAST8','fast_ms','#42dbc4'],['局部 256','local_ms','#ffb25a'],['音频','audio_ms','#5abaff'],['视频交付间隔','video_delivery_ms','#ee90d5']];
   if(rows[0].sol24_ms!==undefined) parts.splice(0,2,['Sol-H3 24L','sol24_ms','#42dbc4']);
   if(!rows.some(r=>r.video_delivery_ms!==undefined)) parts.pop();
   if(rows.some(r=>r.async_copy_ms>0)) parts.push(['并行拷贝（与音频重叠）','async_copy_ms','#d4df66']);
   el('parts').innerHTML=parts.map(([title,key,col])=>'<span style="color:'+col+'">'+title+' '+(regular.length?fmt(regular.reduce((s,r)=>s+(r[key]||0),0)/regular.length,2)+' ms':'')+'</span>').join('　');
   plot('decplot',parts.map(([,key,col])=>[r=>r[key]||0,col]),[],180,0,Math.max(...rows.map(r=>Math.max(...parts.map(([,key])=>r[key]||0))))+5);
 }else el('decplot').innerHTML='';
 plot('memory',[[r=>r.reserved,'#5abaff'],[r=>r.peak,'#ffb25a'],[r=>r.alloc,'#42dbc4']],[],180,Math.min(...rows.map(r=>r.alloc))-.1,Math.max(...rows.map(r=>r.reserved))+.1);
 pick();
}
function pick(){
 const i=+el('slider').value,r=rows[i];
 for(const c of document.querySelectorAll('.cursor'))c.setAttribute('d','M'+(65+917*i/(rows.length-1))+' 12 V'+(c.ownerSVGElement.viewBox.baseVal.height-32));
 el('pick').innerText='#'+i+'   '+fmt(1000*r.dt,1)+' ms   已交付 '+r.v+' 帧 / '+r.a+' 样本   请求后 '+fmt(r.t)+' s\n分配 '+fmt(r.alloc,3)+' GB   峰值 '+fmt(r.peak,3)+' GB   保留 '+fmt(r.reserved,3)+' GB   DiT 图 '+r.graphs;
 if(r.clean_ms!==undefined) el('pick').innerText+='\n去噪 '+fmt(r.denoise_ms,1)+' ms　Clean KV '+fmt(r.clean_ms,1)+' ms';
 if(r.sol24_ms!==undefined) el('pick').innerText+='\nSol-H3 '+fmt(r.sol24_ms,2)+'　音频 '+fmt(r.audio_ms,2)+' ms';
 if(r.fast_ms!==undefined) el('pick').innerText+='\nFAST8 '+fmt(r.fast_ms,2)+'　局部 '+fmt(r.local_ms,2)+'　音频 '+fmt(r.audio_ms,2)+(r.video_delivery_ms===undefined?'':'　视频交付间隔 '+fmt(r.video_delivery_ms,2)+'　音频交付 '+fmt(r.audio_delivery_ms,2))+'　上次回调 '+fmt(r.callback_prev_ms,2)+' ms';
 if(r.async_copy_ms) el('pick').innerText+='　并行拷贝 '+fmt(r.async_copy_ms,2)+' ms';
}
el('slider').oninput=pick;el('sel').onchange=render;el('delay').oninput=render;render();
</script></html>"""


def main():
    out = Path(sys.argv[1])
    datasets = {}
    for name in sys.argv[2:]:
        data = json.loads(Path(name).read_text())
        datasets[Path(name).stem] = data
        with Path(name).with_suffix(".csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(dict.fromkeys(k for row in data["rows"] for k in row)),
            )
            writer.writeheader()
            writer.writerows(data["rows"])
    out.write_text(TEMPLATE.replace("DATASET", json.dumps(datasets)), encoding="utf-8")


if __name__ == "__main__":
    main()
