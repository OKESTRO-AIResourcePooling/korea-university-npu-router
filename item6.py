"""Item 6 step adapter. No saved-run input is accepted for a verdict."""
import argparse, asyncio, collections, contextlib, csv, hashlib, json, math, msvcrt
import os, re, signal, socket, subprocess, sys, time, uuid
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
import run as original
import httpx

# No credentials in the notebook. Read the existing local provisioned configuration.
WORK=Path(os.environ.get('BYSTANDER_NPU_WORKDIR',str(ROOT/'local'/'work'))).expanduser().resolve()
PRIVATE=WORK/'sessions'
PUBLIC=WORK/'results'
ACTIVE=PRIVATE/'active.json'
def emit(s): print(s,flush=True)
def need(cond, text):
    if not cond: raise RuntimeError(text)
def now(): return datetime.now(timezone.utc).isoformat()
def dump(p,x): original.write(p,x)
def read(p): return original.read(p)

@contextlib.contextmanager
def locked():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/'item6.lock').open('a+b') as f:
        if f.tell()==0: f.write(b'0'); f.flush()
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise RuntimeError('item6_already_running') from None
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def profile():
    cfg, models, trace, hashes=original.load_item6_trace()
    caps=[cap for _,_,cap in trace]
    offsets=[offset for _,offset,_ in trace]
    need(len(cfg['backends'])==2 and set(b['name'] for b in cfg['backends'])==set(original.HISTORICAL),'expected_two_backends')
    need(collections.Counter(caps)=={128:192,1024:48} and all(collections.Counter(caps[i:i+20])=={128:16,1024:4} for i in range(0,240,20)),'workload_caps_mismatch')
    need(offsets[0]==0 and all(abs(b-a-1/1.1)<0.001 for a,b in zip(offsets,offsets[1:])),'arrival_rate_mismatch')
    identities={**hashes,'trace_manifest':original.sha(original.INPUTS/'trace-checksums.json'),'router_live.py':original.sha(original.FROZEN/'router_live.py'),
                'run.py':original.sha(ROOT/'runtime'/'run.py'),
                'features.py':original.sha(original.FROZEN/'features.py'),
                'adapter':original.sha(Path(__file__)),
                'private router config':original.sha(original.CONFIG/'router.private.json'),
                'private predictor mapping':original.sha(original.CONFIG/'models.private.json')}
    need(set(models)=={b["name"] for b in cfg["backends"]},'predictor_mapping_mismatch')
    return cfg,models,trace,identities

def ensure_live_inputs():
    need(read(original.INPUTS/'trace-checksums.json')['input_kind']=='operator_supplied',
         'offline_fixture_not_allowed_for_live_test')

def settings():
    a=read(ACTIVE)
    need(re.fullmatch(r'[a-f0-9]{32}',a['id']) is not None,'invalid_session_id')
    return a,PRIVATE/a['id']
def main_client():
    return httpx.AsyncClient(timeout=httpx.Timeout(30,connect=5),limits=httpx.Limits(max_connections=264,max_keepalive_connections=264),trust_env=False)

def port_free(port):
    with socket.socket() as s:
        s.bind(('127.0.0.1',port))

# Dedicated local router port avoids collisions with the original v02 launcher.
original.PORT=18779
original.BASE=f'http://127.0.0.1:{original.PORT}'

async def preflight(client,cfg):
    states=await original.inspect(client,cfg)
    anchor=original.identity(states)
    need({n:[z['num_gpu_blocks'],z['num_gpu_blocks_override']] for n,z in anchor.items()}==original.HISTORICAL,'backend_cache_profile_mismatch')
    return states,anchor

def prepare():
    _,_,trace,ident=profile()
    ensure_live_inputs()
    ident_id=uuid.uuid4().hex
    target=PRIVATE/ident_id
    target.mkdir()
    dump(ACTIVE,{'id':ident_id,'created_utc':now(),'identity':ident})
    emit('WORKLOAD_TOTAL=240')
    emit('CAP_128=192')
    emit('CAP_1024=48')
    emit('GROUPS_16_SHORT_4_LONG=12')
    emit('ARRIVAL_RATE_REQ_S=1.1')
    emit(f'LAST_ARRIVAL_S={trace[-1][1]:.6f}')
    emit('EOS=enabled')
    emit('WORKLOAD_SHA256='+ident['requests.jsonl'])
    emit('ARRIVAL_SHA256='+ident['arrival_trace.jsonl'])
    emit('SESSION_ID='+ident_id)

async def check():
    cfg,_,_,_=profile()
    ensure_live_inputs()
    import torch
    need(torch.cuda.is_available(),'predictor_cuda_unavailable')
    async with main_client() as cl:
        _,a=await preflight(cl,cfg)
    emit('NPU_BACKENDS=2')
    emit('QWEN3_4B_SERVING=OK')
    emit('NPU1_KV_BLOCKS='+a['NPU1']['num_gpu_blocks'])
    emit('NPU2_KV_BLOCKS='+a['NPU2']['num_gpu_blocks'])
    emit('LOCAL_PREDICTOR_CUDA=OK')

def ctrl_handler(stop):
    def requested(_signum,_stack): stop.touch()
    for name in ('SIGINT','SIGBREAK','SIGTERM'):
        sig=getattr(signal,name,None)
        if sig is not None: signal.signal(sig,requested)

async def measure(method):
    session,out=settings()
    cfg,models,trace,ident=profile()
    ensure_live_inputs()
    need(session['identity']==ident,'inputs_or_settings_changed_after_prepare')
    need(not (out/method).exists(),'stage_already_attempted_prepare_fresh_session')
    prior=out/'rr'/'summary.json'
    if method=='bystander':
        need(prior.exists(),'rr_not_run_for_this_session')
        need(read(prior)['successful']==240 and (out/'rr_proof.json').is_file(),'rr_incomplete')
    port_free(original.PORT)
    stop=out/'STOP'
    need(not stop.exists(),'session_stopped_prepare_fresh_session')
    ctrl_handler(stop)
    router=None
    proof={}
    try:
        async with main_client() as client:
            _,anchor=await preflight(client,cfg)
            if method=='bystander':
                need(read(out/'rr_proof.json')['anchor']==anchor,'backend_identity_changed_between_policies')
            await original.wait_idle(client,cfg,anchor)
            need(not stop.exists(),'operator_stop')
            private=out/f'private_{method}'
            private.mkdir()
            environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',
                             ORCHESTRO_LIVE_DISPATCH=str(private/'dispatch_live.jsonl'))
            dest=out/'private_router'
            # perform() reads only this directory. Keep each policy's original
            # routing proof before preparing the next router.
            if dest.exists(): dest.rename(out/'private_router_rr')
            private.rename(dest)
            environment['ORCHESTRO_LIVE_DISPATCH']=str(dest/'dispatch_live.jsonl')
            with (dest/'router_console.log').open('w',encoding='utf-8') as log:
                router=subprocess.Popen([sys.executable,str(original.FROZEN/'router_live.py'),
                    '--config',str(original.CONFIG/'router.private.json'),
                    '--device-model-map',str(original.CONFIG/'models.private.json'),
                    '--output-dir',str(dest),'--port',str(original.PORT),'--seed','2057'],
                    cwd=original.FROZEN,env=environment,stdout=log,stderr=subprocess.STDOUT)
                await original.wait_router(client,router,stop)
                startup=read(dest/'router_startup.json')
                devices=startup['predictor_device']
                need(isinstance(devices,dict) and set(devices)==set(models) and set(devices.values())=={'cuda'},'predictor_not_loaded_on_cuda')
                art=startup.get('device_model_artifacts') or startup.get('model_artifacts') or {}
                art_hashes={n:art.get(n,{}).get('directory_sha256') for n in models}
                if method=='bystander':
                    need(read(out/'rr_proof.json')['predictor_hashes']==art_hashes,'predictor_changed_between_policies')
                if method=='bystander': emit('RR_PRECEDING_COMPLETED='+str(read(prior)['successful']))
                emit('POLICY_START='+method)
                summary,rows,telemetry=await original.perform(client,cfg,trace,method,out,anchor,router,stop)
                need(not summary['fatal'] and not stop.exists(),'phase_failed_or_stopped')
                need(summary['successful']==240 and summary['sent']==240 and summary['failed']==summary['not_sent']==0,'not_all_requests_completed')
                need(summary['router_logged']==240 and sum(summary['routes'].values())==240,'routing_evidence_incomplete')
                need(method!='bystander' or summary['predictions_used']>0,'bystander_gate_never_used')
                need(method!='rr' or summary['predictions_used']==0,'rr_unexpected_prediction')
                proof={'session_id':session['id'],'policy':method,'completed_utc':now(),'anchor':anchor,
                       'predictor_hashes':art_hashes,'summary_sha256':original.sha(out/method/'summary.json'),
                       'requests_sha256':original.sha(out/method/'requests.csv'),
                       'routing_sha256':original.sha(out/method/'routing.json')}
                dump(out/f'{method}_proof.json',proof)
                show(method,summary)
                emit('PREDICTOR_REQUESTS='+str(summary['predictions_used']))
                for row in rows: emit(f"REQUEST_RESULT {row['index']} {row['backend']} {row['e2e_ms']:.3f}")
    finally:
        if router is not None and router.poll() is None:
            router.terminate()
            try: router.wait(timeout=8)
            except subprocess.TimeoutExpired: router.kill(); router.wait(timeout=8)

def show(m,s):
    key=m.upper()
    emit(f"{key}_COMPLETED={s['successful']}")
    emit(f"{key}_E2E_MEAN_MS={s['e2e_ms_mean']:.3f}")
    emit(f"{key}_E2E_P95_MS={s['e2e_ms_p95']:.3f}")
    emit(f"{key}_ELAPSED_S={s['elapsed_s']:.6f}")
    emit(f"{key}_REQ_S={s['successful']/s['elapsed_s']:.9f}")

def compared():
    session,out=settings()
    _,_,_,ident=profile()
    ensure_live_inputs()
    need(session['identity']==ident and not (out/'STOP').exists(),'session_not_current_or_stopped')
    rr,by=[read(out/f'{m}_proof.json') for m in ('rr','bystander')]
    need(rr['anchor']==by['anchor'] and rr['predictor_hashes']==by['predictor_hashes'],'environment_mismatch')
    data=[]
    for m,p in zip(('rr','bystander'),(rr,by)):
        files=out/m
        need(p['session_id']==session['id'] and p['policy']==m,'different_session')
        for name,key in [('summary.json','summary_sha256'),('requests.csv','requests_sha256'),('routing.json','routing_sha256')]:
            need(original.sha(files/name)==p[key],'result_file_changed')
        s=read(files/'summary.json')
        need(s['successful']==s['planned']==s['sent']==240 and s['failed']==s['not_sent']==0 and not s['fatal'],'incomplete')
        data.append(s)
    for k,s in zip(('rr','bystander'),data): show(k,s)
    emit('IDENTICAL_WORKLOAD_AND_NPU_CONFIG=OK')
    return session,out,data

def compare(final=False):
    session,out,(r,b)=compared()
    if not final: return
    rr=240/r['elapsed_s']
    bs=240/b['elapsed_s']
    rate=(bs-rr)/rr*100
    judgment='충족' if rate>=10 else '미충족'
    record=PUBLIC/session['id']
    record.mkdir(parents=True,exist_ok=True)
    full={'session':session['id'],'source':'fresh_live','started_utc':session['created_utc'],'recorded_utc':now(),
          'comparison':{'rr':r,'bystander':b},'improvement_pct':rate,'threshold_pct':10,'verdict':judgment}
    dump(record/'comparison.json',full)
    for m in ('rr','bystander'):
        for name in ('requests.csv','telemetry.csv','routing.json','summary.json'):
            import shutil
            shutil.copyfile(out/m/name,record/f'{m}_{name}')
    with (record/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(('policy','complete','elapsed_s','e2e_mean_ms','e2e_p95_ms','req_s'))
        for m,x in zip(('RR','BYSTANDER'),(r,b)):
            w.writerow((m,240,x['elapsed_s'],x['e2e_ms_mean'],x['e2e_ms_p95'],240/x['elapsed_s']))
    # Preserve the threshold boundary when printing numeric result.
    (record/'summary.md').write_text(
        '# Item 6 paired measurement (local tool, not a certificate)\n\n'
        '| Policy | Completed | Mean E2E (ms) | P95 E2E (ms) | Duration (s) | req/s |\n'
        '|---|---:|---:|---:|---:|---:|\n'
        + ''.join(f"| {m} | {x['successful']} | {x['e2e_ms_mean']:.3f} | {x['e2e_ms_p95']:.3f} | {x['elapsed_s']:.6f} | {240/x['elapsed_s']:.9f} |\n" for m,x in [('RR',r),('BYSTANDER',b)])
        + f'\nRR-relative improvement: {rate:.3f}% (threshold: 10%).\n',encoding='utf-8')
    emit('IMPROVEMENT_PCT='+repr(rate))
    emit('VERDICT='+judgment)
    emit('EVIDENCE_SESSION='+session['id'])

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=('validate','check','prepare','rr','bystander','compare','report'))
    c=p.parse_args().cmd
    clock=time.perf_counter()
    if c != 'validate': emit('ITEM6_OPEN_CLI: not examiner sign-off or a certificate')
    try:
        with locked():
            if c=='validate':
                profile()
                emit('INPUT_AND_SETTINGS_OK=240')
            elif c=='check': asyncio.run(check())
            elif c=='prepare': prepare()
            elif c in ('rr','bystander'): asyncio.run(measure(c))
            else: compare(final=c=='report')
        emit(f'STEP_DURATION_S={time.perf_counter()-clock:.3f}')
        return 0
    except Exception as e:
        tag = str(e) if type(e) is RuntimeError and re.fullmatch('[a-zA-Z0-9_-]{1,100}',str(e)) else type(e).__name__
        emit('ERROR='+tag)
        emit(f'STEP_DURATION_S={time.perf_counter()-clock:.3f}')
        return 2

if __name__=='__main__': sys.exit(cli())
