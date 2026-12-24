// Train vs validation loss per epoch. One y-axis, 2px lines, legend + end labels,
// hover crosshair with tooltip, and a table view. Colours validated on #151d27.
import {useMemo, useRef, useState} from 'react';
import type {Epoch} from './api';

const W = 640, H = 240, M = {top:16, right:112, bottom:30, left:48};
const SERIES = [
  {key:'train_loss' as const, label:'Train loss', color:'var(--series-1)'},
  {key:'val_loss' as const, label:'Validation loss', color:'var(--series-2)'},
];

function ticks(min:number, max:number, count=4){
  const step = (max-min)/count; return Array.from({length:count+1},(_,i)=>min+step*i);
}

export function LossChart({history}:{history:Epoch[]}){
  const [hover,setHover] = useState<number|null>(null);
  const [table,setTable] = useState(false);
  const svg = useRef<SVGSVGElement>(null);
  const geometry = useMemo(()=>{
    if(!history.length) return null;
    const values = history.flatMap(h=>[h.train_loss,h.val_loss]);
    let lo = Math.min(...values), hi = Math.max(...values);
    const pad = (hi-lo)*0.08 || 0.05; lo = Math.max(0,lo-pad); hi = hi+pad;
    const first = history[0].epoch, last = Math.max(history.at(-1)!.epoch, first+1);
    const x = (e:number)=>M.left+(e-first)/(last-first)*(W-M.left-M.right);
    const y = (v:number)=>M.top+(1-(v-lo)/(hi-lo))*(H-M.top-M.bottom);
    return {lo,hi,first,last,x,y};
  },[history]);

  if(!geometry) return <p className="muted">Loss charts appear after the first epoch finishes.</p>;
  const {lo,hi,first,last,x,y} = geometry;
  const xTicks = Array.from(new Set(ticks(first,last,Math.min(5,last-first)).map(Math.round)));
  const point = hover===null ? null : history[hover];

  function move(event:React.PointerEvent<SVGSVGElement>){
    const box = svg.current!.getBoundingClientRect();
    const px = (event.clientX-box.left)/box.width*W;
    let best = 0;
    history.forEach((h,i)=>{ if(Math.abs(x(h.epoch)-px)<Math.abs(x(history[best].epoch)-px)) best=i; });
    setHover(best);
  }

  const ends = SERIES.map(s=>({...s, value:history.at(-1)![s.key]}));
  // Keep the two end labels apart when the lines finish close together.
  const labelY = ends.map(e=>y(e.value));
  if(Math.abs(labelY[0]-labelY[1])<14){ const mid=(labelY[0]+labelY[1])/2, up=labelY[0]<=labelY[1]?-1:1;
    labelY[0]=mid+up*7; labelY[1]=mid-up*7; }

  return <figure className="chart">
    <div className="chart-head">
      <div className="legend" aria-hidden="true">{SERIES.map(s=><span key={s.key}><b style={{background:s.color}}/>{s.label}</span>)}</div>
      <button className="link" onClick={()=>setTable(!table)} aria-pressed={table}>{table?'Show chart':'Show table'}</button>
    </div>
    {table ? <div className="table-wrap"><table>
      <caption className="sr-only">Loss per epoch</caption>
      <thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Seconds</th></tr></thead>
      <tbody>{history.map(h=><tr key={h.epoch}><td>{h.epoch}</td><td>{h.train_loss.toFixed(4)}</td><td>{h.val_loss.toFixed(4)}</td><td>{h.seconds.toFixed(0)}</td></tr>)}</tbody>
    </table></div> :
    <div className="chart-box">
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img" onPointerMove={move} onPointerLeave={()=>setHover(null)}
           aria-label={`Loss over ${history.length} epochs. Latest train ${ends[0].value.toFixed(3)}, validation ${ends[1].value.toFixed(3)}.`}>
        {ticks(lo,hi).map(t=><g key={t}>
          <line x1={M.left} x2={W-M.right} y1={y(t)} y2={y(t)} className="grid"/>
          <text x={M.left-8} y={y(t)+4} textAnchor="end" className="axis">{t.toFixed(2)}</text>
        </g>)}
        {xTicks.map(t=><text key={t} x={x(t)} y={H-8} textAnchor="middle" className="axis">{t}</text>)}
        <text x={W-M.right} y={H-8} textAnchor="start" dx={6} className="axis">epoch</text>
        {SERIES.map(s=><polyline key={s.key} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
          points={history.map(h=>`${x(h.epoch)},${y(h[s.key])}`).join(' ')}/>)}
        {history.length===1 && SERIES.map(s=><circle key={s.key} cx={x(history[0].epoch)} cy={y(history[0][s.key])} r={4} fill={s.color}/>)}
        {ends.map((e,i)=><text key={e.key} x={x(history.at(-1)!.epoch)+8} y={labelY[i]+4} className="end-label">{e.label.split(' ')[0]} {e.value.toFixed(3)}</text>)}
        {point && <g>
          <line x1={x(point.epoch)} x2={x(point.epoch)} y1={M.top} y2={H-M.bottom} className="crosshair"/>
          {SERIES.map(s=><circle key={s.key} cx={x(point.epoch)} cy={y(point[s.key])} r={4.5} fill={s.color} stroke="var(--panel)" strokeWidth={2}/>)}
        </g>}
        <rect x={M.left} y={M.top} width={W-M.left-M.right} height={H-M.top-M.bottom} fill="transparent"/>
      </svg>
      {point && <div className="tooltip" style={{left:`${x(point.epoch)/W*100}%`}}>
        <strong>Epoch {point.epoch}</strong>
        {SERIES.map(s=><span key={s.key}><b style={{background:s.color}}/>{s.label} <em>{point[s.key].toFixed(4)}</em></span>)}
        <span className="muted">{point.seconds.toFixed(0)} s</span>
      </div>}
    </div>}
  </figure>;
}
