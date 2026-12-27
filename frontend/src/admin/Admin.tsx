import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {api, ApiError, isDemo, sampleUrl} from './api';
import type {Controls, Overview, Run, RunDetail, Settings, TestOptions, TestResult} from './api';
import {LossChart} from './LossChart';
import './admin.css';

const REFRESH_MS = 15000;
type Tab = 'live'|'new'|'history'|'test';
type Confirm = {title:string; lines:string[]; action:string; run:()=>Promise<void>};

const short = (text?:string|null, n=8)=>text ? text.slice(0,n) : '—';
function ago(iso?:string|null){
  if(!iso) return '—';
  const s = Math.max(0,(Date.now()-Date.parse(iso))/1000);
  if(s<60) return `${Math.round(s)} s ago`; if(s<3600) return `${Math.round(s/60)} min ago`;
  if(s<86400) return `${Math.round(s/3600)} h ago`; return `${Math.round(s/86400)} d ago`;
}
function duration(seconds?:number|null){
  if(seconds===null || seconds===undefined) return '—';
  if(seconds<90) return `${Math.round(seconds)} s`; if(seconds<5400) return `${Math.round(seconds/60)} min`;
  return `${(seconds/3600).toFixed(1)} h`;
}
const when = (iso?:string|null)=>iso ? new Date(iso).toLocaleString([], {dateStyle:'medium', timeStyle:'short'}) : '—';
const message = (e:unknown)=>e instanceof Error ? e.message : 'Something went wrong.';

function StatePill({run}:{run:Pick<Run,'state'|'stalled'>}){
  const label = run.stalled ? 'stopped' : run.state;
  return <span className={`pill pill-${run.state}`}><i aria-hidden="true"/>{label}</span>;
}

function Sample({runId, name, alt}:{runId:string; name:string; alt:string}){
  const [src,setSrc] = useState<string|null>(null); const [failed,setFailed] = useState(false);
  useEffect(()=>{ let url:string|null=null, alive=true; setFailed(false);
    sampleUrl(runId,name).then(u=>{ url=u; if(alive) setSrc(u); }).catch(()=>alive&&setFailed(true));
    return ()=>{ alive=false; if(url?.startsWith('blob:')) URL.revokeObjectURL(url); }; },[runId,name]);
  if(failed) return <p className="muted">Sample unavailable.</p>;
  return src ? <img className="sample" src={src} alt={alt}/> : <div className="sample placeholder" aria-busy="true"/>;
}

function Login({onDone, configured}:{onDone:()=>void; configured:boolean}){
  const [password,setPassword] = useState(''); const [error,setError] = useState(''); const [busy,setBusy] = useState(false);
  async function submit(e:React.FormEvent){ e.preventDefault(); setBusy(true); setError('');
    try{ await api.login(password); onDone(); }catch(err){ setError(message(err)); }finally{ setBusy(false); } }
  return <form className="login panel" onSubmit={submit}>
    <h1>Admin</h1>
    <p className="muted">Training, live runs and deployments for the landscape model.</p>
    {!configured && <div className="notice warn">The admin password is not set on this server (ADMIN_PASSWORD secret).</div>}
    <label htmlFor="password">Password</label>
    <input id="password" type="password" autoComplete="current-password" value={password} onChange={e=>setPassword(e.target.value)} autoFocus/>
    {isDemo && <small>Demo mode: the password is <code>demo</code>.</small>}
    <button className="primary" disabled={busy||!password}>{busy?'Checking…':'Log in'}</button>
    {error && <div className="notice error" role="alert">{error}</div>}
  </form>;
}

function ConfirmDialog({confirm, onClose}:{confirm:Confirm|null; onClose:()=>void}){
  const ref = useRef<HTMLDialogElement>(null); const [busy,setBusy] = useState(false); const [error,setError] = useState('');
  useEffect(()=>{ const d = ref.current; if(!d) return; if(confirm && !d.open){ setError(''); d.showModal(); } if(!confirm && d.open) d.close(); },[confirm]);
  async function go(){ if(!confirm) return; setBusy(true); setError('');
    try{ await confirm.run(); onClose(); }catch(e){ setError(message(e)); }finally{ setBusy(false); } }
  return <dialog ref={ref} className="dialog" onClose={()=>!busy && onClose()}>
    {confirm && <>
      <h2>{confirm.title}</h2>
      <ul>{confirm.lines.map(l=><li key={l}>{l}</li>)}</ul>
      {error && <div className="notice error" role="alert">{error}</div>}
      <div className="dialog-actions">
        <button className="secondary" onClick={onClose} disabled={busy}>Cancel</button>
        <button className="primary" onClick={go} disabled={busy}>{busy?'Working…':confirm.action}</button>
      </div>
    </>}
  </dialog>;
}

function NewRun({overview, active, ask}:{overview:Overview; active:Run|undefined; ask:(c:Confirm)=>void}){
  const [form,setForm] = useState<Settings>(overview.defaults);
  const [lo,hi] = overview.limits.per_combination, [elo,ehi] = overview.limits.epochs;
  const valid = form.per_combination>=lo && form.per_combination<=hi && form.per_combination%8===0 &&
                form.epochs>=elo && form.epochs<=ehi && Number.isInteger(form.seed) && form.seed>=0;
  // Measured on a Kaggle T4: ~27 s per epoch for the large model at 8 images per combination.
  const perEpoch = 27*(form.per_combination/8)*(form.model_size==='small'?0.55:1);
  const preset = overview.model_presets[form.model_size];
  const set = (key:keyof Settings)=>(e:React.ChangeEvent<HTMLInputElement|HTMLSelectElement>)=>
    setForm({...form, [key]: key==='model_size' ? e.target.value : Number(e.target.value)});
  const images = 432*4 + 408*form.per_combination;
  return <section className="panel">
    <h2>New run</h2>
    <p className="muted">Runs on Kaggle (T4 GPU). Data is generated there from code; the fixed test set never changes.</p>
    {active && <div className="notice warn">Run {active.run_id} is {active.state}. Only one training run at a time.</div>}
    <div className="form-grid">
      <label>Images per combination<input type="number" min={lo} max={hi} step={8} value={form.per_combination} onChange={set('per_combination')}/>
        <small>Multiple of 8. ≈ {images.toLocaleString()} images in total.</small></label>
      <label>Epochs<input type="number" min={elo} max={ehi} value={form.epochs} onChange={set('epochs')}/>
        <small>Training stops early if validation stops improving.</small></label>
      <label>Batch size<select value={form.batch_size} onChange={set('batch_size')}>{overview.limits.batch_sizes.map(b=><option key={b}>{b}</option>)}</select></label>
      <label>Model size<select value={form.model_size} onChange={set('model_size')}>{Object.keys(overview.model_presets).map(k=><option key={k}>{k}</option>)}</select>
        <small>{preset.n_layer} layers · {preset.n_head} heads · width {preset.n_embd}</small></label>
      <label>Seed<input type="number" min={0} value={form.seed} onChange={set('seed')}/></label>
    </div>
    <p className="estimate">Estimate: ~{duration(perEpoch)} per epoch, up to ~{duration(perEpoch*form.epochs+180)} in total.</p>
    <button className="primary" disabled={!valid || !!active} onClick={()=>ask({
      title:'Start training on Kaggle?', action:'Start training',
      lines:[`${form.per_combination} images per combination (≈ ${images.toLocaleString()} images)`, `${form.epochs} epochs, batch size ${form.batch_size}`,
             `${form.model_size} model, seed ${form.seed}`, `Uses Kaggle GPU quota: up to ~${duration(perEpoch*form.epochs+180)}`,
             'Nothing is deployed automatically.'],
      run:async()=>{ await api.start(form); }})}>Start training</button>
  </section>;
}

function LiveRun({run, detail, ask}:{run:Run|undefined; detail:RunDetail|null; ask:(c:Confirm)=>void}){
  const [pick,setPick] = useState<string|null>(null);
  useEffect(()=>setPick(null),[run?.run_id]);
  if(!run) return <section className="panel"><h2>Live run</h2><p className="muted">No runs yet. Start one under New run.</p></section>;
  const d = detail && detail.run_id===run.run_id ? detail : null;
  const total = run.max_epochs || 0; const pct = total ? Math.min(100, run.epoch/total*100) : 0;
  const samples = run.samples.filter(s=>/epoch_\d+/.test(s));
  const shown = pick ?? samples.at(-1) ?? run.samples.at(-1);
  return <section className="panel">
    <div className="title-row"><h2>{run.state==='queued'||run.state==='running' ? 'Live run' : 'Latest run'}</h2><StatePill run={run}/></div>
    <p className="mono muted">{run.run_id}</p>
    {run.state==='failed' && <div className="notice error" role="alert">
      <strong>Failed{run.stage?` at ${run.stage}`:''}.</strong> {run.reason}
      {d?.error?.log_tail && <details><summary>Last log lines</summary><pre>{d.error.log_tail}</pre></details>}
      {run.launch?.url && <p><a href={run.launch.url} target="_blank" rel="noreferrer">Open the GitHub launch ↗</a></p>}
      {run.has_checkpoint && <button className="secondary" onClick={()=>ask({title:'Resume this run on Kaggle?', action:'Resume',
        lines:[`Continue ${run.run_id} from epoch ${run.epoch}`, `Same settings, up to ${run.max_epochs} epochs`, 'Uses Kaggle GPU quota.'],
        run:async()=>{ await api.resume(run.run_id); }})}>Resume from epoch {run.epoch}</button>}
    </div>}
    {run.state==='queued' && <div className="notice">Waiting for Kaggle to give this run a GPU. Usually 1–3 minutes, but when Kaggle is busy it can take an hour or more; it starts by itself. Do not start another run meanwhile.</div>}
    <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={run.epoch}><span style={{width:`${pct}%`}}/></div>
    <dl className="stats">
      <div><dt>Epoch</dt><dd>{run.epoch} / {total||'—'}</dd></div>
      <div><dt>Train loss</dt><dd>{run.train_loss?.toFixed(4) ?? '—'}</dd></div>
      <div><dt>Validation loss</dt><dd>{run.val_loss?.toFixed(4) ?? '—'}</dd></div>
      <div><dt>Time per epoch</dt><dd>{duration(run.epoch_seconds_avg)}</dd></div>
      <div><dt>Time left</dt><dd>{run.state==='running' ? duration(run.eta_seconds) : '—'}</dd></div>
      <div><dt>Last update</dt><dd>{ago(run.updated_utc)}</dd></div>
    </dl>
    <TokenizerNote t={run.tokenizer}/>
    <h3>Loss</h3>
    {d ? <LossChart history={d.history}/> : <p className="muted">Loading…</p>}
    <h3>Samples</h3>
    {shown ? <>
      <Sample runId={run.run_id} name={shown} alt={`Sample sheet ${shown}`}/>
      {samples.length>1 && <label className="slider">Epoch {shown.match(/\d+/)?.[0].replace(/^0+/,'')}
        <input type="range" min={0} max={samples.length-1} value={Math.max(0,samples.indexOf(shown))} onChange={e=>setPick(samples[Number(e.target.value)])}/></label>}
      <small>Same scenes and seeds every epoch, so sheets are comparable over time.</small>
    </> : <p className="muted">Sample sheets appear after each epoch.</p>}
  </section>;
}

const pct1 = (x?:number)=> x==null ? '—' : `${(x*100).toFixed(1)}%`;

/** What the automatic tokenizer check decided for this run. */
function TokenizerNote({t}:{t?:Run['tokenizer']}){
  if(!t || t.vocab_size==null) return null;
  // A missed target is not a failure: training goes on with the closest tokenizer it could build.
  if(t.warning) return <div className="notice warn"><strong>Tokenizer:</strong> {t.warning}</div>;
  const ref = t.limit!=null ? ` Target: at most ${pct1(t.limit)} per scene type.` : '';
  return <p className="muted small">{t.extended
    ? `Tokenizer extended automatically: ${t.base_vocab} → ${t.vocab_size} codes (+${t.added_tokens}). Pixels it could not reproduce: ${pct1(t.bad_pixels_before)} → ${pct1(t.bad_pixels_after)} in the worst scene (${t.worst_combination}).${ref}`
    : `Tokenizer covers this data: ${t.vocab_size} codes, worst scene ${pct1(t.bad_pixels_after)} unreproduced pixels; no extension needed.${ref}`}</p>;
}

function Deployments({overview, ask}:{overview:Overview; ask:(c:Confirm)=>void}){
  const dep = overview.deployments; const job = overview.deploy_job;
  const previous = dep?.history?.[0];
  return <section className="panel">
    <div className="title-row"><h2>Live model</h2>{overview.mlflow && <a className="link" href="/admin/mlflow/" target="_blank" rel="noreferrer">Open MLflow ↗</a>}</div>
    {dep?.error && <div className="notice error">{dep.error}</div>}
    <dl className="stats">
      <div><dt>Serving now</dt><dd className="mono">{overview.serving.version ?? (overview.serving.loading?'loading…':'—')}</dd></div>
      <div><dt>Deployed</dt><dd>{when(dep?.active?.deployed_utc)}</dd></div>
      <div><dt>Test image</dt><dd>{dep?.active?.smoke ? `${dep.active.smoke.seconds} s` : '—'}</dd></div>
      <div><dt>Previous</dt><dd className="mono">{previous?.version ?? '—'}</dd></div>
    </dl>
    {overview.serving.error && <div className="notice error">Model failed to load: {overview.serving.error}</div>}
    {job && job.state!=='idle' && <div className={`notice ${job.state==='failed'?'error':''}`} role="status">
      {job.state==='running' && <><span className="spinner"/> {job.action}: {job.step}</>}
      {job.state==='succeeded' && <>Last {job.action} succeeded: {job.version} is live.</>}
      {job.state==='failed' && <>Last {job.action} failed: {job.error} The previous model is still serving.</>}
    </div>}
    <button className="secondary" disabled={!previous || job?.state==='running'} onClick={()=>previous && ask({
      title:'Roll back the live model?', action:'Roll back',
      lines:[`From ${dep!.active.version}`, `Back to ${previous.version}`, 'One test image is generated before switching.'],
      run:async()=>{ await api.rollback(); }})}>Roll back to previous</button>
  </section>;
}

function History({runs, overview, onView, ask}:{runs:Run[]; overview:Overview; onView:(id:string)=>void; ask:(c:Confirm)=>void}){
  const live = overview.deployments?.active?.version; const busy = overview.deploy_job?.state==='running';
  if(!runs.length) return <section className="panel"><h2>Runs history</h2><p className="muted">No runs yet.</p></section>;
  return <section className="panel">
    <h2>Runs history</h2>
    <div className="table-wrap"><table className="runs">
      <thead><tr><th>Run</th><th>State</th><th>Settings</th><th>Data version</th><th>Best val loss</th><th>Epochs</th><th>Samples</th><th/></tr></thead>
      <tbody>{runs.map(r=><tr key={r.run_id} className={r.run_id===live?'is-live':''}>
        <td><span className="mono">{r.run_id}</span><br/><small>{when(r.created_utc)} · {short(r.git_commit)}</small></td>
        <td><StatePill run={r}/>{r.run_id===live && <span className="pill pill-live">live</span>}
          {r.state==='failed' && <small className="reason">{r.reason}</small>}</td>
        <td><small>{r.settings.per_combination}/comb · {r.settings.epochs} ep<br/>batch {r.settings.batch_size} · {r.settings.model_size} · seed {r.settings.seed}{r.tokenizer?.vocab_size ? <><br/>{r.tokenizer.vocab_size} codes{r.tokenizer.extended ? ' (extended)' : ''}</> : null}</small></td>
        <td className="mono"><small title={r.data_version?.manifest_sha256}>{short(r.data_version?.manifest_sha256,10)}</small></td>
        <td>{r.best_val_loss?.toFixed(4) ?? '—'}</td>
        <td>{r.epoch}/{r.max_epochs ?? '—'}</td>
        <td>{r.samples.length ? <div className="thumb"><Sample runId={r.run_id} name={r.samples.at(-1)!} alt={`Latest sample for ${r.run_id}`}/></div> : '—'}</td>
        <td><div className="actions">
          <button className="link" onClick={()=>onView(r.run_id)}>View</button>
          {r.state==='finished' && r.has_best && r.run_id!==live && <button className="secondary small" disabled={busy} onClick={()=>ask({
            title:'Deploy this run?', action:'Deploy',
            lines:[`Make ${r.run_id} the public model`, `Best validation loss ${r.best_val_loss?.toFixed(4)}`,
                   'It is published as an immutable release and one test image is generated first.',
                   `Current model (${live ?? '—'}) stays live if anything fails, and you can roll back.`],
            run:async()=>{ await api.deploy(r.run_id); }})}>Deploy</button>}
          {r.state==='failed' && r.has_checkpoint && <button className="secondary small" onClick={()=>ask({
            title:'Resume this run on Kaggle?', action:'Resume', lines:[`Continue from epoch ${r.epoch}`, 'Uses Kaggle GPU quota.'],
            run:async()=>{ await api.resume(r.run_id); }})}>Resume</button>}
        </div></td>
      </tr>)}</tbody>
    </table></div>
  </section>;
}

const FIELD_LABELS:Record<string,string> = {sky:'Sky', landform:'Landform', ground:'Ground', water:'Water', objects:'Objects'};
const blocked = (excluded:Record<string,string>[], scene:Record<string,string>)=>
  excluded.find(rule=>Object.entries(rule).every(([k,v])=>scene[k]===v));

type TestImage = {image_base64:string; seed:number; seconds:number; scene:Record<string,string>; warning:string|null};
type TestBatch = {id:number; model:string; version:string; epoch:number|null; temperature:number; mixed:boolean;
  scene:Record<string,string>; total:number; images:TestImage[]; state:'running'|'done'|'stopped'|'failed'; error?:string};
const MAX_IMAGES = 32;
const sceneText = (scene:Record<string,string>)=>Object.values(scene).join(' / ');

function TestGenerator(){
  const [options,setOptions] = useState<TestOptions|null>(null);
  const [model,setModel] = useState('live');
  const [scene,setScene] = useState<Record<string,string>>({sky:'day', landform:'plains', ground:'grass', water:'lake', objects:'trees'});
  const [seed,setSeed] = useState(''); const [temperature,setTemperature] = useState(1);
  const [count,setCount] = useState('1'); const [mixed,setMixed] = useState(false);
  const [known,setKnown] = useState<Record<string,Controls>>({});   // what each model was trained with
  const [batches,setBatches] = useState<TestBatch[]>([]);
  const [busy,setBusy] = useState(false); const [error,setError] = useState('');
  const stop = useRef(false);

  useEffect(()=>{ api.testOptions().then(o=>{ setOptions(o);
    const k:Record<string,Controls> = {}; o.models.forEach(m=>{ if(m.controls) k[m.id]=m.controls; }); setKnown(k);
  }).catch(e=>setError(message(e))); },[]);
  if(!options) return <section className="panel"><h2>Test generator</h2>
    {error ? <div className="notice error" role="alert">{error}</div> : <p className="muted">Loading…</p>}</section>;

  const controls = known[model];
  const unknown = !mixed && controls ? Object.keys(scene).filter(f=>!controls[f]?.includes(scene[f])).map(f=>`${f}=${scene[f]}`) : [];
  const rule = !mixed && blocked(options.excluded, scene);
  const chosen = options.models.find(m=>m.id===model);
  const seedValue = seed.trim()==='' ? undefined : Number(seed);
  const seedValid = seedValue===undefined || (Number.isInteger(seedValue) && seedValue>=0 && seedValue<=2147483000-MAX_IMAGES);
  const total = Number(count); const countValid = Number.isInteger(total) && total>=1 && total<=MAX_IMAGES;

  function pickScene(limitTo?:Controls){
    // A random combination the generator draws, using only values the model knows (when known).
    const next:Record<string,string> = {};
    for(let i=0;i<100;i++){
      for(const [f,values] of Object.entries(options!.fields)){
        const allowed = limitTo ? values.filter(v=>limitTo[f]?.includes(v)) : values;
        next[f]=allowed[Math.floor(Math.random()*allowed.length)];
      }
      if(!blocked(options!.excluded,next)) break;
    }
    return {...next};
  }
  const update = (id:number, change:(b:TestBatch)=>TestBatch)=>setBatches(list=>list.map(b=>b.id===id?change(b):b));

  async function generate(){
    setBusy(true); setError(''); stop.current = false;
    const id = Date.now(); const base = seedValue ?? Math.floor(Math.random()*(2147483000-MAX_IMAGES));
    const batch:TestBatch = {id, model, version:chosen?.label ?? model, epoch:null, temperature, mixed, scene:{...scene},
                             total, images:[], state:'running'};
    setBatches(list=>[batch, ...list].slice(0,6));
    let limits = known[model];
    // One image per request, so a long batch never times out and each image shows as soon as it is ready.
    for(let i=0;i<total;i++){
      if(stop.current){ update(id, b=>({...b, state:'stopped'})); setBusy(false); return; }
      const target = mixed ? pickScene(limits) : scene;
      try{
        const r = await api.testGenerate({model, scene:target, seed:base+i, temperature, count:1});
        limits = r.controls; setKnown(k=>({...k, [model]:r.controls}));
        update(id, b=>({...b, version:r.version, epoch:r.epoch,
          images:[...b.images, {...r.images[0], scene:r.scene, warning:r.warning}]}));
      }catch(e){
        update(id, b=>({...b, state:'failed', error:message(e)})); setBusy(false); return;
      }
    }
    update(id, b=>({...b, state:'done'})); setBusy(false);
  }

  return <section className="panel">
    <h2>Test generator</h2>
    <p className="muted">Pick any scene and any model. Nothing is published and the public site is not affected.
      Loading a run for the first time takes about a minute; then each image takes about 6 seconds.</p>
    <div className="form-grid">
      <label>Model<select value={model} disabled={busy} onChange={e=>setModel(e.target.value)}>
        {options.models.map(m=><option key={m.id} value={m.id}>
          {m.id==='live' ? m.label : `${m.label} · ${m.state} · epoch ${m.epoch}${m.best_val_loss!=null?` · best val ${m.best_val_loss.toFixed(3)}`:''}`}
        </option>)}</select>
        {chosen && chosen.id!=='live' && chosen.state!=='finished' && <small>{chosen.state==='failed'
          ? 'This run stopped early: uses its best saved epoch.' : 'Still training: uses its best epoch so far.'}</small>}</label>
      {Object.entries(options.fields).map(([field,values])=><label key={field}>{FIELD_LABELS[field] ?? field}
        <select value={scene[field]} disabled={mixed||busy} onChange={e=>setScene({...scene, [field]:e.target.value})}>
          {values.map(v=><option key={v} value={v}>{v}{controls && !controls[field]?.includes(v) ? ' (not in this model)' : ''}</option>)}
        </select></label>)}
      <label>Number of images<input type="number" min={1} max={MAX_IMAGES} value={count} disabled={busy}
        onChange={e=>setCount(e.target.value)}/><small>1 to {MAX_IMAGES}. About {Math.max(1,Math.round(total*6/60))} min for {countValid?total:'—'}.</small></label>
      <label>Seed<input type="number" min={0} placeholder="random" value={seed} disabled={busy} onChange={e=>setSeed(e.target.value)}/>
        <small>Empty = random. Images use this seed, +1, +2, … Same seed + scene + model = same image.</small></label>
      <label>Temperature<input type="number" min={0.5} max={1.5} step={0.05} value={temperature} disabled={busy}
        onChange={e=>setTemperature(Number(e.target.value))}/><small>Lower = safer, higher = more variety. Public site uses 1.0.</small></label>
    </div>
    <label className="check"><input type="checkbox" checked={mixed} disabled={busy} onChange={e=>setMixed(e.target.checked)}/>
      A different random scene for each image <span className="muted small">(only combinations the generator draws and the model knows)</span></label>
    {rule && <div className="notice warn">The generator never draws {Object.entries(rule).map(([k,v])=>`${k}=${v}`).join(' with ')},
      so no model has seen it. You can still try it: expect a blend.</div>}
    {unknown.length>0 && <div className="notice warn">This model was not trained with {unknown.join(', ')}. Pick another model or value.</div>}
    <div className="test-actions">
      <button className="primary" disabled={busy || !seedValid || !countValid || unknown.length>0 || temperature<0.5 || temperature>1.5}
        onClick={generate}>{busy ? 'Generating…' : total>1 && countValid ? `Generate ${total} images` : 'Generate'}</button>
      {busy ? <button className="secondary" onClick={()=>{ stop.current = true; }}>Stop</button>
            : <button className="secondary" disabled={mixed} onClick={()=>setScene(pickScene())}>Random scene</button>}
    </div>
    {error && <div className="notice error" role="alert">{error}</div>}
    {batches.map(b=><div key={b.id} className="test-result">
      <h3>{b.mixed ? 'Random scenes' : sceneText(b.scene)} <span className="muted">· {b.version}{b.epoch!=null?` (epoch ${b.epoch})`:''} ·
        temperature {b.temperature} · {b.images.length}/{b.total}{b.state==='running'?' — generating…':b.state==='stopped'?' — stopped':''}</span></h3>
      {b.state==='running' && <div className="progress"><span style={{width:`${100*b.images.length/b.total}%`}}/></div>}
      {!b.mixed && b.images[0]?.warning && <p className="small muted">{b.images[0].warning}</p>}
      {b.error && <div className="notice error" role="alert">{b.error}</div>}
      <div className={`test-images${b.total>4?' many':''}`}>{b.images.map(img=><figure key={img.seed}>
        <img className="sample" src={`data:image/png;base64,${img.image_base64}`} alt={`${sceneText(img.scene)}, seed ${img.seed}`}/>
        <figcaption className="small muted">{b.mixed && <span className="scene-name">{sceneText(img.scene)}</span>}
          seed {img.seed} · {img.seconds} s <button className="link" onClick={()=>{ setSeed(String(img.seed)); setMixed(false); setScene(img.scene); }}>reuse</button></figcaption>
      </figure>)}</div>
    </div>)}
  </section>;
}

export default function Admin(){
  const [session,setSession] = useState<{configured:boolean; authenticated:boolean}|null>(null);
  const [overview,setOverview] = useState<Overview|null>(null);
  const [runs,setRuns] = useState<Run[]>([]);
  const [detail,setDetail] = useState<RunDetail|null>(null);
  const [focus,setFocus] = useState<string|null>(null);
  const [tab,setTab] = useState<Tab>('live');
  const [error,setError] = useState('');
  const [confirm,setConfirm] = useState<Confirm|null>(null);
  const [updated,setUpdated] = useState<Date|null>(null);

  const active = useMemo(()=>runs.find(r=>r.state==='queued'||r.state==='running'),[runs]);
  const shownRun = useMemo(()=>runs.find(r=>r.run_id===focus) ?? active ?? runs[0],[runs,focus,active]);

  const refresh = useCallback(async()=>{
    try{
      // Overview first: the page still opens (and says what is missing) when
      // run history is unavailable, e.g. before HF_TOKEN is set.
      const runsCall = api.runs();
      runsCall.catch(()=>{});
      setOverview(await api.overview()); setUpdated(new Date());
      const r = await runsCall;
      setRuns(r.runs); setError('');
      const target = r.runs.find(x=>x.run_id===focus) ?? r.runs.find(x=>x.state==='queued'||x.state==='running') ?? r.runs[0];
      if(target) setDetail(await api.run(target.run_id));
    }catch(e){
      if(e instanceof ApiError && e.status===401){ setSession(s=>s?{...s, authenticated:false}:s); return; }
      setError(message(e));
    }
  },[focus]);

  useEffect(()=>{ api.session().then(setSession).catch(e=>setError(message(e))); },[]);
  useEffect(()=>{
    if(!session?.authenticated) return;
    refresh(); const timer = window.setInterval(refresh, REFRESH_MS);
    return ()=>window.clearInterval(timer);
  },[session?.authenticated, refresh]);

  const ask = (c:Confirm)=>setConfirm({...c, run:async()=>{ await c.run(); setTab(c.action==='Start training'||c.action==='Resume'?'live':tab); setFocus(null); await refresh(); }});

  return <div className="admin">
    <header className="admin-head">
      <a className="brand" href="/"><span className="mark">▦</span> small worlds<span className="brand-note">/ admin</span></a>
      {isDemo && <span className="pill pill-queued">demo data</span>}
      {session?.authenticated && <div className="head-actions">
        <span className="muted small">{updated ? `Updated ${ago(updated.toISOString())} · refreshes every 15 s` : 'Loading…'}</span>
        <button className="link" onClick={refresh}>Refresh</button>
        <button className="link" onClick={async()=>{ await api.logout(); setSession({...session, authenticated:false}); }}>Log out</button>
      </div>}
    </header>
    {error && <div className="notice error" role="alert">{error}</div>}
    {!session ? <p className="muted">Loading…</p> :
     !session.authenticated ? <Login configured={session.configured} onDone={()=>setSession({...session, authenticated:true})}/> :
     !overview ? <p className="muted">Loading…</p> : <>
      <nav className="tabs" aria-label="Admin sections">
        {(['live','new','history','test'] as Tab[]).map(t=><button key={t} aria-pressed={tab===t} onClick={()=>setTab(t)}>
          {t==='live'?'Live run':t==='new'?'New run':t==='history'?'Runs history':'Test generator'}{t==='live'&&active && <i aria-label="active"/>}</button>)}
      </nav>
      {tab==='new' && <NewRun overview={overview} active={active} ask={ask}/>}
      {tab==='live' && <LiveRun run={shownRun} detail={detail} ask={ask}/>}
      {tab==='test' && <TestGenerator/>}
      {tab==='history' && <><Deployments overview={overview} ask={ask}/>
        <History runs={runs} overview={overview} ask={ask} onView={id=>{ setFocus(id); setTab('live'); }}/></>}
    </>}
    <ConfirmDialog confirm={confirm} onClose={()=>setConfirm(null)}/>
  </div>;
}
