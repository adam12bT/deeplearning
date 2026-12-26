// Admin API client. Same-origin paths only; the session is an HttpOnly cookie
// the page cannot read. ?demo=1 swaps in fake data for reviewing the screens.
import {fakeApi} from './fake';

export type Settings = {per_combination:number; epochs:number; batch_size:number; model_size:string; seed:number};
export type Epoch = {epoch:number; train_loss:number; val_loss:number; seconds:number; lr?:number};
export type Tokenizer = {release?:string; sha256?:string; extended?:boolean; vocab_size?:number; base_vocab?:number;
  added_tokens?:number; bad_pixels_before?:number; bad_pixels_after?:number; baseline?:number|null; limit?:number|null; worst_combination?:string|null; warning?:string|null};
export type RunState = 'queued'|'running'|'finished'|'failed';
export type Run = {
  run_id:string; state:RunState; reason:string|null; stalled:boolean; stage:string|null;
  epoch:number; max_epochs:number|null; settings:Partial<Settings>&{git_commit?:string};
  model:Record<string,number>|null; data_version:{manifest_sha256?:string; test_fingerprint?:string; images?:number}|null;
  git_commit:string|null; gpu:string|null; created_utc:string|null; updated_utc:string|null; finished_utc:string|null;
  train_loss:number|null; val_loss:number|null; best_val_loss:number|null;
  epoch_seconds_avg:number|null; eta_seconds:number|null; samples:string[];
  tokenizer?:Tokenizer|null;
  has_checkpoint:boolean; has_best:boolean; launch:{status:string; conclusion:string|null; url:string}|null;
};
export type RunDetail = Run & {history:Epoch[]; error:{stage:string; message:string; log_tail:string}|null;
  sessions:{started_utc:string; git_commit:string; gpu:string}[]};
export type Deployed = {version:string; run_id:string|null; deployed_utc:string|null; source?:string;
  smoke?:{seconds:number; seed:number}};
export type DeployJob = {state:'idle'|'running'|'succeeded'|'failed'; action?:string; run_id?:string|null;
  step?:string; error?:string; started_utc?:string; finished_utc?:string; version?:string};
export type Overview = {
  limits:{per_combination:[number,number]; epochs:[number,number]; batch_sizes:number[]};
  model_presets:Record<string,{n_layer:number; n_head:number; n_embd:number}>; defaults:Settings;
  serving:{version:string|null; loading:boolean; error:string|null};
  deployments:{active:Deployed; history:Deployed[]; error?:string}|null; deploy_job:DeployJob|null; mlflow:boolean;
};

export type Controls = Record<string,string[]>;
export type TestModel = {id:string; label:string; ready:boolean; state?:RunState; epoch?:number;
  best_val_loss?:number|null; controls:Controls|null};
export type TestOptions = {fields:Controls; excluded:Record<string,string>[]; models:TestModel[]};
export type TestRequest = {model:string; scene:Record<string,string>; seed?:number; temperature:number; count:number};
export type TestResult = {model:string; version:string; epoch:number; scene:Record<string,string>; temperature:number;
  images:{image_base64:string; seed:number; seconds:number}[]; controls:Controls; warning:string|null};

export class ApiError extends Error {
  constructor(message:string, public status:number, public code:string){super(message);}
}

const demo = new URLSearchParams(window.location.search).has('demo');
export const isDemo = demo;

async function request<T>(method:string, path:string, body?:unknown):Promise<T> {
  if(demo) return fakeApi(method, path, body) as Promise<T>;
  const response = await fetch('/api/admin'+path, {method, credentials:'same-origin',
    headers:{'X-Admin':'1', ...(body!==undefined ? {'Content-Type':'application/json'}:{})},
    body:body!==undefined ? JSON.stringify(body):undefined});
  const data = await response.json().catch(()=>null);
  if(!response.ok) throw new ApiError(data?.error?.message || `Request failed (${response.status})`, response.status, data?.error?.code || 'error');
  return data as T;
}

export const api = {
  session:()=>request<{configured:boolean; authenticated:boolean}>('GET','/session'),
  login:(password:string)=>request<{authenticated:boolean}>('POST','/login',{password}),
  logout:()=>request<{authenticated:boolean}>('POST','/logout'),
  overview:()=>request<Overview>('GET','/overview'),
  runs:()=>request<{runs:Run[]}>('GET','/runs'),
  run:(id:string)=>request<RunDetail>('GET','/runs/'+id),
  start:(settings:Settings)=>request<Run>('POST','/runs',settings),
  resume:(id:string, epochs?:number)=>request<Run>('POST',`/runs/${id}/resume`,{epochs}),
  deploy:(run_id:string)=>request<DeployJob>('POST','/deploy',{run_id}),
  rollback:()=>request<DeployJob>('POST','/rollback'),
  testOptions:()=>request<TestOptions>('GET','/playground'),
  testGenerate:(body:TestRequest)=>request<TestResult>('POST','/playground/generate',body),
};

// Sample images need the admin header, so they are fetched, not linked.
export async function sampleUrl(runId:string, name:string):Promise<string> {
  if(demo) return fakeSample(name);
  const response = await fetch(`/api/admin/runs/${runId}/${name}`, {headers:{'X-Admin':'1'}, credentials:'same-origin'});
  if(!response.ok) throw new ApiError('Sample unavailable', response.status, 'sample');
  return URL.createObjectURL(await response.blob());
}

function fakeSample(name:string):string {
  // A small labelled placeholder so the demo shows where samples appear.
  const canvas = document.createElement('canvas'); canvas.width = 192; canvas.height = 120;
  const g = canvas.getContext('2d')!;
  const epoch = Number(name.match(/\d+/)?.[0] ?? 9);
  const sky = g.createLinearGradient(0,0,0,70); sky.addColorStop(0,'#2b6fb0'); sky.addColorStop(1,'#c3dcd9');
  g.fillStyle = sky; g.fillRect(0,0,192,70);
  g.fillStyle = '#5f6f7d'; g.beginPath(); g.moveTo(0,70);
  for(let x=0;x<=192;x+=12) g.lineTo(x, 40+Math.sin(x/(9+epoch))*14+(x%24?4:0)); g.lineTo(192,70); g.fill();
  g.fillStyle = '#4c8a3c'; g.fillRect(0,70,192,25); g.fillStyle = '#3a78b8'; g.fillRect(0,95,192,25);
  g.fillStyle = '#ffffff'; g.font = '11px sans-serif'; g.fillText('demo '+name.replace('samples/',''),6,14);
  return canvas.toDataURL();
}
