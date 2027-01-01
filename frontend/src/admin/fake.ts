// Fake admin backend for ?demo=1: a live run that advances over time, finished
// runs, a failed run, and working deploy / roll back. Nothing leaves the browser.
import type {Deployed, DeployJob, Epoch, Run, RunDetail, Settings} from './api';

const started = Date.now();
const iso = (msAgo:number)=>new Date(Date.now()-msAgo).toISOString();
const curve = (n:number, scale=1):Epoch[] => Array.from({length:n},(_,i)=>{
  const e=i+1; return {epoch:e, train_loss:+(0.55+1.9/(e*0.9+0.4)*scale).toFixed(4),
    val_loss:+(0.6+1.6/(e*0.8+0.5)*scale+(e>18?(e-18)*0.004:0)).toFixed(4), seconds:118+((e*37)%19), lr:3e-4};
});
const base = (id:string, settings:Settings, history:Epoch[], extra:Partial<RunDetail>):RunDetail => ({
  run_id:id, state:'finished', reason:null, stalled:false, stage:'finished', epoch:history.length,
  max_epochs:settings.epochs, settings, model:{n_layer:6,n_head:6,n_embd:384},
  data_version:{manifest_sha256:'41af2d04460aebd63b1aac5ad7fee6d8ee29d99c43d4772f246a7db2155da080',
    test_fingerprint:'004582c48f75b482d1c482705b71e30e8c4284daab5002cdb8fc81c9556a58c5', images:19584},
  git_commit:'253593e52b31b1246294ef03aee6d056c60cc847', gpu:'Tesla T4', created_utc:iso(86400000),
  updated_utc:iso(80000000), finished_utc:iso(80000000), train_loss:history.at(-1)?.train_loss??null,
  val_loss:history.at(-1)?.val_loss??null, best_val_loss:history.length?Math.min(...history.map(h=>h.val_loss)):null,
  epoch_seconds_avg:120, eta_seconds:0, samples:history.map(h=>`samples/epoch_${String(h.epoch).padStart(3,'0')}.png`),
  tokenizer:{release:'landscape-large-v1', extended:false, vocab_size:2048, base_vocab:2048, added_tokens:0,
    bad_pixels_before:0.004, bad_pixels_after:0.004, worst_combination:'dawn/volcano/rock/ocean/settlement', warning:null},
  has_checkpoint:true, has_best:true, launch:null, history, error:null,
  sessions:[{started_utc:iso(86400000), git_commit:'253593e52b31b1246294ef03aee6d056c60cc847', gpu:'Tesla T4'}], ...extra});

const runs:RunDetail[] = [
  base('run-20261222-091500-1a2b3c', {per_combination:32,epochs:30,batch_size:16,model_size:'large',seed:26431}, curve(24),
       {created_utc:iso(2*86400000), finished_utc:iso(2*86400000-3e6), updated_utc:iso(2*86400000-3e6)}),
  base('run-20261223-140000-4d5e6f', {per_combination:32,epochs:20,batch_size:32,model_size:'small',seed:7}, curve(20,1.15),
       {created_utc:iso(86400000), tokenizer:{release:'landscape-large-v1', extended:true, vocab_size:2650, base_vocab:2048,
        added_tokens:602, bad_pixels_before:0.231, bad_pixels_after:0.006, worst_combination:'night/mountains/snow/none/trees', warning:null}}),
  base('run-20261223-200000-778899', {per_combination:64,epochs:30,batch_size:16,model_size:'large',seed:26431}, curve(7),
       {state:'failed', stage:'training', reason:'No update for 41 minutes: the Kaggle session probably stopped (time limit, quota or crash). You can resume from the last saved epoch.',
        stalled:true, finished_utc:null, created_utc:iso(50000000), updated_utc:iso(40000000)}),
];
let live:RunDetail|null = null;
let deployments:{active:Deployed; history:Deployed[]} = {
  active:{version:'run-20261222-091500-1a2b3c', run_id:'run-20261222-091500-1a2b3c', deployed_utc:iso(3600000*20), smoke:{seconds:14.2,seed:0}},
  history:[{version:'landscape-large-v1', run_id:null, deployed_utc:null, source:'registry'}]};
let job:DeployJob = {state:'idle'};

function advance(){
  if(!live || live.state!=='running' && live.state!=='queued') return;
  const elapsed = (Date.now()-Date.parse(live.created_utc!))/1000;
  if(elapsed<12){live.state='queued'; live.stage='launching'; return;}
  live.state='running'; live.stage='training';
  const done = Math.min(live.max_epochs!, Math.floor((elapsed-12)/8));   // one demo epoch every 8 s
  live.history = curve(done); live.epoch = done;
  live.samples = live.history.map(h=>`samples/epoch_${String(h.epoch).padStart(3,'0')}.png`);
  live.train_loss = live.history.at(-1)?.train_loss??null; live.val_loss = live.history.at(-1)?.val_loss??null;
  live.best_val_loss = done?Math.min(...live.history.map(h=>h.val_loss)):null;
  live.epoch_seconds_avg = done?121:null; live.eta_seconds = done?(live.max_epochs!-done)*121:null;
  live.updated_utc = new Date().toISOString();
  if(done>=live.max_epochs!){live.state='finished'; live.stage='finished'; live.finished_utc=live.updated_utc; live.eta_seconds=0;}
}

const summary = (r:RunDetail):Run => { const {history, error, sessions, ...rest} = r; void history; void error; void sessions; return rest; };
const all = ()=>{ advance(); return [...(live?[live]:[]), ...runs.slice().reverse()]; };
const wait = (ms=250)=>new Promise(r=>setTimeout(r,ms));
const fail = (status:number, message:string)=>Object.assign(new Error(message),{status,code:'demo'});

export async function fakeApi(method:string, path:string, body?:unknown):Promise<unknown> {
  await wait();
  if(path==='/session') return {configured:true, authenticated:sessionStorage.getItem('demo-login')==='1'};
  if(path==='/login'){ if((body as {password:string}).password!=='demo') throw fail(401,'Wrong password. In demo mode the password is "demo".');
    sessionStorage.setItem('demo-login','1'); return {authenticated:true}; }
  if(path==='/logout'){ sessionStorage.removeItem('demo-login'); return {authenticated:false}; }
  if(path==='/overview') return {limits:{per_combination:[8,256],epochs:[1,100],batch_sizes:[8,16,32,64]},
    model_presets:{small:{n_layer:4,n_head:4,n_embd:256},large:{n_layer:6,n_head:6,n_embd:384}},
    defaults:{per_combination:32,epochs:30,batch_size:16,model_size:'large',seed:26431},
    serving:{version:deployments.active.version, loading:job.state==='running', error:null},
    deployments, deploy_job:job, mlflow:true};
  if(path==='/runs' && method==='GET') return {runs:all().map(summary)};
  if(path==='/runs' && method==='POST'){
    if(all().some(r=>r.state==='queued'||r.state==='running')) throw fail(409,'A run is still active; one run at a time.');
    const s = body as Settings;
    const id = `run-${new Date().toISOString().replace(/[-:T]/g,'').slice(0,8)}-${new Date().toISOString().slice(11,19).replace(/:/g,'')}-${Math.random().toString(16).slice(2,8)}`;
    if(live) runs.push(live);
    live = base(id, s, [], {state:'queued', stage:'launching', created_utc:new Date().toISOString(), finished_utc:null,
      updated_utc:new Date().toISOString(), samples:[], has_best:false, epoch_seconds_avg:null, eta_seconds:null});
    return summary(live);
  }
  const resume = path.match(/^\/runs\/(.+)\/resume$/);
  if(resume){ const r = runs.find(x=>x.run_id===resume[1]); if(!r) throw fail(404,'Unknown run');
    r.state='finished'; r.stalled=false; r.reason=null; r.history=curve(r.max_epochs!); r.epoch=r.max_epochs!; return summary(r); }
  const one = path.match(/^\/runs\/([^/]+)$/);
  if(one){ const r = all().find(x=>x.run_id===one[1]); if(!r) throw fail(404,'Unknown run'); return r; }
  if(path==='/deploy' || path==='/rollback'){
    if(job.state==='running') throw fail(409,'A deployment is already in progress.');
    const target:Deployed|undefined = path==='/deploy'
      ? {version:(body as {run_id:string}).run_id, run_id:(body as {run_id:string}).run_id, deployed_utc:null}
      : deployments.history[0];
    if(!target) throw fail(409,'There is no earlier model to roll back to.');
    job = {state:'running', action:path.slice(1), run_id:target.run_id, step:'Publishing the release', started_utc:new Date().toISOString()};
    setTimeout(()=>{ job = {...job, step:'Loading and generating one test image'}; }, 2500);
    setTimeout(()=>{
      const previous = deployments.active;
      const history = path==='/deploy' ? [previous, ...deployments.history] : [previous, ...deployments.history.slice(1)];
      deployments = {active:{...target, deployed_utc:new Date().toISOString(), smoke:{seconds:13.8,seed:0}}, history};
      job = {...job, state:'succeeded', step:'Done', version:target.version, finished_utc:new Date().toISOString()};
    }, 6000);
    return job;
  }
  if(path==='/playground') return {fields:DEMO_FIELDS, excluded:[{ground:'marsh',landform:'mountains'},{ground:'marsh',landform:'volcano'}],
    models:[{id:'live', label:`Live model (${deployments.active.version})`, ready:true,
             controls:{...DEMO_FIELDS, ground:['grass','sand','rock']}},
            ...all().filter(r=>r.has_best).map(r=>({id:r.run_id, label:r.run_id, ready:true, state:r.state, epoch:r.epoch,
              best_val_loss:r.best_val_loss, controls:null}))]};
  if(path==='/playground/generate'){
    const b = body as {model:string; scene:Record<string,string>; seed?:number; temperature:number; count:number};
    const seed = b.seed ?? Math.floor(Math.random()*1e6);
    await wait(700);
    return {model:b.model, version:b.model==='live'?deployments.active.version:b.model, epoch:20, scene:b.scene,
      temperature:b.temperature, controls:DEMO_FIELDS,
      warning:b.scene.ground==='marsh'&&b.scene.landform!=='plains'?'The generator never draws this combination: expect a blend.':null,
      images:Array.from({length:b.count},(_,i)=>({image_base64:demoScene(b.scene, seed+i), seed:seed+i, seconds:5.8}))};
  }
  throw fail(404,'Unknown demo route '+path);
}

const DEMO_FIELDS = {sky:['dawn','day','night','sunset'], landform:['plains','mountains','volcano','floating'],
  ground:['grass','sand','rock','marsh','autumn','jungle'], water:['none','river','lake','ocean'], objects:['none','trees','settlement']};

function demoScene(scene:Record<string,string>, seed:number):string {
  // A flat placeholder in the scene's colours; the real page shows the model's image.
  const c = document.createElement('canvas'); c.width = 64; c.height = 64; const g = c.getContext('2d')!;
  const sky:Record<string,string> = {dawn:'#b9a3b8', day:'#6fa6d0', night:'#18213f', sunset:'#d98a6a'};
  const ground:Record<string,string> = {grass:'#5b884c', sand:'#c59e60', rock:'#7a7f7e', marsh:'#606c3e', autumn:'#a66c36', jungle:'#2e6432'};
  g.fillStyle = sky[scene.sky]; g.fillRect(0,0,64,40); g.fillStyle = ground[scene.ground]; g.fillRect(0,36+(seed%4),64,30);
  if(scene.landform!=='plains'){ g.fillStyle = scene.landform==='volcano'?'#4f4d4f':'#6b7a86';
    g.beginPath(); g.moveTo(8,40); g.lineTo(30+(seed%7),14); g.lineTo(56,40); g.fill(); }
  if(scene.water!=='none'){ g.fillStyle = '#3a78a0'; g.fillRect(20,50,24,6); }
  return c.toDataURL('image/png').split(',')[1];
}
