"""Finite paired test around the original October KT Cloud NPU router."""
import argparse, asyncio, csv, hashlib, json, math, os, re, subprocess, sys, time, uuid
from collections import Counter
from pathlib import Path

import httpx

HOST = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("BYSTANDER_NPU_CONFIG", str(HOST.parent / "config"))).expanduser().resolve()
ROUTER_CONFIG = CONFIG / "router.json"
MODELS_CONFIG = CONFIG / "models.json"
INPUTS = Path(os.environ.get("BYSTANDER_NPU_INPUTS", str(HOST.parent / "local" / "inputs"))).expanduser().resolve()
FROZEN = HOST / "frozen"
PORT = 18769
BASE = f"http://127.0.0.1:{PORT}"
HISTORICAL = {"NPU1": ["770", "None"], "NPU2": ["386", "193"]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").split('\n') if x.strip()]


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs)-1)*p
    lo, hi = math.floor(i), math.ceil(i)
    return round(xs[lo]*(hi-i) + xs[hi]*(i-lo), 3) if lo != hi else round(xs[lo], 3)


def info(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S") + " " + message, flush=True)


def load_item6_trace():
    cfg = read(ROUTER_CONFIG)
    model_map = read(MODELS_CONFIG)
    manifest = read(INPUTS/"trace-checksums.json")
    if manifest.get("input_kind") not in {"offline_fixture", "operator_supplied"}:
        raise RuntimeError("invalid_trace_input_kind")
    expected = {row["Name"]: row["Hash"].lower() for row in manifest["files"]}
    if set(expected) != {"requests.jsonl", "arrival_trace.jsonl"}:
        raise RuntimeError("unexpected_trace_manifest_entries")
    for fn, digest in expected.items():
        if sha(INPUTS/fn) != digest:
            raise RuntimeError("frozen_input_hash_mismatch")
    workload, arrival = rows(INPUTS/"requests.jsonl"), rows(INPUTS/"arrival_trace.jsonl")
    if len(workload) != 240 or len(arrival) != 240:
        raise RuntimeError("unexpected_trace_length")
    for i,(w,a) in enumerate(zip(workload,arrival)):
        if a["sample_id"] != w["sample_id"] or a["index"] != i:
            raise RuntimeError("trace_alignment_mismatch")
    trace = [(w,a["offset_s"],w["max_tokens"]) for w,a in zip(workload,arrival)]
    return cfg, model_map, trace, expected


async def inspect(client, cfg, telemetry=False):
    async def one(b):
        base = b["base_url"].rstrip("/")
        j, p = await asyncio.gather(client.get(base+"/metrics?format=json"),client.get(base+"/metrics"))
        j.raise_for_status()
        p.raise_for_status()
        m = j.json()
        if m.get("status")!="success":
            raise RuntimeError("queue_metrics_missing")
        st = {}
        for fld in ("engine_running_requests","engine_waiting_requests"):
            val = m[fld]
            if type(val) not in (int,float) or not math.isfinite(val) or val < 0 or int(val)!=val:
                raise RuntimeError("queue_metrics_invalid")
            st[fld] = int(val)
        specs = [ln for ln in p.text.splitlines() if ln.startswith("vllm:cache_config_info{")]
        boot = re.search(r"(?m)^process_start_time_seconds\s+(\S+)", p.text)
        if len(specs)!=1 or not boot:
            raise RuntimeError("backend_identity_metrics_missing")
        fields = dict(re.findall(r'([A-Za-z0-9_]+)="([^"]*)"',specs[0]))
        st.update({key:fields[key] for key in ("num_gpu_blocks","num_gpu_blocks_override","block_size","enable_prefix_caching")})
        st["boot"] = float(boot[1])
        kv = re.search(r"(?m)^vllm:kv_cache_usage_perc(?:\{[^\n]*\})?\s+(\S+)",p.text)
        st["logical_kv_pct"] = float(kv[1])*100 if kv else None
        generation=[]
        for name, labels, value in re.findall(r"(?m)^(vllm:generation_tokens_total)(\{[^\n]*\})?\s+(\S+)",p.text):
            if labels and 'model_name="'+cfg["model_id"]+'"' not in labels:
                continue
            num=float(value)
            if math.isfinite(num) and num>=0:
                generation.append(num)
        st["generation_tokens_total"] = int(sum(generation)) if generation else None
        st["observed_epoch"] = time.time()
        if st["enable_prefix_caching"].lower()!="true":
            raise RuntimeError("prefix_cache_configuration_changed")
        if not telemetry:
            resp=await client.get(base+"/v1/models")
            resp.raise_for_status()
            if cfg["model_id"] not in {v["id"] for v in resp.json()["data"]}:
                raise RuntimeError("served_model_mismatch")
        return b["name"],st
    return dict(await asyncio.gather(*(one(b) for b in cfg["backends"])))


def identity(states):
    return {n:{k:m[k] for k in ("boot","num_gpu_blocks","num_gpu_blocks_override","block_size","enable_prefix_caching")}
            for n,m in states.items()}


async def wait_idle(client,cfg,anchor,seconds=75):
    limit=time.monotonic()+seconds
    consecutive=0
    while time.monotonic()<limit:
        snapshot=await inspect(client,cfg,True)
        if identity(snapshot)!=anchor:
            raise RuntimeError("backend_identity_changed")
        if all(not(s["engine_running_requests"] or s["engine_waiting_requests"]) for s in snapshot.values()):
            consecutive+=1
            if consecutive>=2:
                return snapshot
        else:
            consecutive=0
        await asyncio.sleep(1)
    raise RuntimeError("backends_not_idle")


def atomic_csv(path, records, fields):
    with path.open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


async def perform(client,cfg,trace,method,out,anchor,router,stop):
    from time import perf_counter as now
    if stop.exists():
        raise RuntimeError("operator_stop")
    await wait_idle(client,cfg,anchor)
    initial=await inspect(client,cfg,True)
    if identity(initial)!=anchor: raise RuntimeError("backend_identity_changed")
    run_id=uuid.uuid4().hex
    response=await client.post(BASE+"/set_algorithm",json={"algorithm":method,"seed":2057,"run_id":run_id})
    response.raise_for_status()
    phase=out/method
    phase.mkdir()
    write(phase/"live_begin.json",{"run_id":run_id,"planned":len(trace),"baseline":{
        n:state["generation_tokens_total"] for n,state in initial.items()}})
    write(out/"live_stage.json",{"phase":method,"stage":"running","epoch":time.time()})
    salt=uuid.uuid4().hex
    records, telemetry, pending = [], [], []
    (phase/"requests.jsonl").touch()
    done=asyncio.Event()
    sem=asyncio.Semaphore(256)
    def append(name,row):
        with (phase/name).open("a",encoding="utf-8") as dst:
            dst.write(json.dumps(row,ensure_ascii=False)+"\n")

    async def monitor():
        while not done.is_set():
            try:
                states=await inspect(client,cfg,True)
                if identity(states)!=anchor:
                    done.set()
                    raise RuntimeError("backend_identity_changed")
                for key,value in states.items():
                    row={"policy":method,"elapsed_s":round(max(now()-t0,0),3),"backend":key,**value}
                    telemetry.append(row)
                    append("telemetry.jsonl",row)
            except RuntimeError:
                raise
            except (httpx.HTTPError,KeyError,ValueError):
                row={"policy":method,"elapsed_s":round(max(now()-t0,0),3),"sample_error":"telemetry_unavailable"}
                telemetry.append(row)
                append("telemetry.jsonl",row)
            try:
                await asyncio.wait_for(done.wait(),timeout=1)
            except asyncio.TimeoutError:
                pass

    async def one(i,w,offset,cap):
        row={"policy":method,"index":i+1,"sample_id":w["sample_id"],"planned_s":round(offset,6),
             "max_tokens":cap,"request_id":f"{run_id}-{i+1:03}","sent":False,"ok":False}
        try:
            async with sem:
                if stop.exists() or done.is_set():
                    row["error"]="stopped_before_submit"
                    return
                start=now()
                row["submit_s"]=round(start-t0,6)
                row["submit_lag_ms"]=round((start-t0-offset)*1000,3)
                if start-t0-offset>1:
                    row["error"]="dispatch_lag_exceeded_1s"
                    return
                data={"model":cfg["model_id"],"messages":w["messages"],"max_tokens":cap,
                      "stream":True,"stream_options":{"include_usage":True},"temperature":0,
                      "ignore_eos":False,"cache_salt":salt,"chat_template_kwargs":{"enable_thinking":False}}
                first=usage=finish=None
                marker=False
                digest=hashlib.sha256()
                async def receive():
                    nonlocal first,usage,finish,marker
                    row["sent"]=True
                    append("live_client.jsonl",{"index":i+1,"stage":"sent","epoch":time.time()})
                    async with client.stream("POST",BASE+"/v1/chat/completions",json=data,
                                             headers={"X-Request-Id":row["request_id"]},timeout=600) as resp:
                        row["http_status"]=resp.status_code
                        row["backend"]=resp.headers.get("x-selected-device")
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            event=line[5:].strip()
                            if event=="[DONE]":
                                marker=True
                                continue
                            frame=json.loads(event)
                            if frame.get("error"):
                                raise RuntimeError("stream_error")
                            if frame.get("usage"):
                                usage=frame["usage"]
                            for choice in frame.get("choices",[]):
                                delta=choice.get("delta",{})
                                content=(delta.get("content") or "")+(delta.get("reasoning_content") or "")
                                if content:
                                    if first is None:
                                        first=now()
                                        append("live_client.jsonl",{"index":i+1,"stage":"first","epoch":time.time(),
                                            "ttft_ms":round((first-start)*1000,3)})
                                    digest.update(content.encode("utf-8"))
                                finish=choice.get("finish_reason") or finish
                await asyncio.wait_for(receive(),timeout=600)
                last=now()
                if first is not None:
                    row["ttft_ms"]=round((first-start)*1000,3)
                    row["arrival_to_first_ms"]=round((first-t0-offset)*1000,3)
                row.update(finish_reason=finish,sse_done=marker,done_s=round(last-t0,6),
                           e2e_ms=round((last-start)*1000,3),arrival_to_done_ms=round((last-t0-offset)*1000,3))
                if (not marker or first is None or finish not in ("stop","length") or not isinstance(usage,dict)
                    or type(usage.get("completion_tokens")) is not int or not 0<usage["completion_tokens"]<=cap
                    or type(usage.get("prompt_tokens")) is not int or usage["prompt_tokens"]<=0
                    or row.get("backend") not in anchor):
                    raise RuntimeError("incomplete_sse_or_usage")
                row.update(ok=True,output_tokens=usage["completion_tokens"],prompt_tokens=usage["prompt_tokens"],
                           output_sha256=digest.hexdigest())
        except asyncio.CancelledError:
            row["error"]="cancelled_by_operator"
            raise
        except Exception as e:
            row["error"]=str(e) if type(e) is RuntimeError else type(e).__name__
        finally:
            records.append(row)
            append("requests.jsonl",row)
            append("live_client.jsonl",{"index":i+1,
                "stage":"complete" if row["ok"] else ("failed" if row["sent"] else "not_sent"),
                "epoch":time.time(),"e2e_ms":row.get("e2e_ms") if row["ok"] else None})
            if len(records)%10==0 or len(records)==len(trace):
                info(f"{method}: completed {len(records)}/{len(trace)}; OK {sum(r['ok'] for r in records)}")

    t0=now()+.15
    watch=asyncio.create_task(monitor())
    fatal=None
    try:
        for i,(w,offset,cap) in enumerate(trace):
            await asyncio.sleep(max(0,t0+offset-now()))
            if stop.exists():
                raise RuntimeError("operator_stop")
            if done.is_set() or router.poll() is not None:
                raise RuntimeError("backend_changed_or_router_exited")
            pending.append(asyncio.create_task(one(i,w,offset,cap)))
    except RuntimeError as ex:
        fatal=str(ex)
    finally:
        remaining=set(pending)
        while remaining and not stop.exists():
            _,remaining=await asyncio.wait(remaining,timeout=.25)
        if stop.exists():
            fatal="operator_stop"
            for task in remaining:
                task.cancel()
        await asyncio.gather(*pending,return_exceptions=True)
        done.set()
        try:
            await watch
        except RuntimeError as ex:
            fatal=str(ex)
    # The live monitor has stopped. Publish the measured final drain sample,
    # rather than leaving its last in-flight reading on the completed screen.
    try:
        final_states=await wait_idle(client,cfg,anchor)
    except Exception as ex:
        fatal=fatal or ("drain_"+type(ex).__name__)
        final_states={n:{"sample_error":"final_telemetry_unavailable"} for n in anchor}
    for key,value in final_states.items():
        row={"policy":method,"elapsed_s":round(max(now()-t0,0),3),"backend":key,**value}
        telemetry.append(row)
        append("telemetry.jsonl",row)
    try:
        result=await client.get(BASE+"/status")
        result.raise_for_status()
        status=result.json()
    except Exception:
        status={}
        fatal=fatal or "router_status_unavailable"
    audits={}
    found=out/"private_router"/"routing_requests.jsonl"
    if found.exists():
        for r in rows(found):
            if r.get("run_id")==run_id:
                audits[r["request_id"]]=r
    audit_public=[]
    for row in records:
        route=audits.get(row["request_id"],{})
        if route:
            safe={k:route.get(k) for k in ("request_id","selected_device","gate_active","prediction_used","predictions_seconds",
                    "candidate_names","fallback","fj_threshold_seconds","backend_e2e_seconds")}
            if route.get("prediction_start_epoch") and route.get("prediction_end_epoch"):
                safe["prediction_ms"]=round((route["prediction_end_epoch"]-route["prediction_start_epoch"])*1000,3)
            audit_public.append(safe)
            row.update(gate_active=safe["gate_active"],slm_used=safe["prediction_used"],fallback=safe["fallback"],
                       prediction_ms=safe.get("prediction_ms"))
    records.sort(key=lambda x:x["index"])
    atomic_csv(phase/"requests.csv",records,["policy","index","sample_id","request_id","planned_s","submit_s","submit_lag_ms","sent","ok","backend","http_status","max_tokens","prompt_tokens","output_tokens","finish_reason","sse_done","ttft_ms","e2e_ms","arrival_to_first_ms","arrival_to_done_ms","done_s","output_sha256","gate_active","slm_used","prediction_ms","fallback","error"])
    atomic_csv(phase/"telemetry.csv",telemetry,["policy","elapsed_s","backend","engine_running_requests","engine_waiting_requests","logical_kv_pct","num_gpu_blocks","num_gpu_blocks_override","sample_error","generation_tokens_total","observed_epoch"])
    write(phase/"routing.json",audit_public)
    ok=[r for r in records if r["ok"]]
    elapsed=max((r["done_s"] for r in ok),default=0)
    sent=sum(r["sent"] for r in records)
    summary={"policy":method,"planned":len(trace),"sent":sent,"successful":len(ok),"failed":sent-len(ok),
             "not_sent":len(trace)-sent,"elapsed_s":elapsed,"req_s":round(len(ok)/elapsed,4) if elapsed else None,
             "output_tokens":sum(r["output_tokens"] for r in ok),"predictions_used":sum(r.get("slm_used") is True for r in records),
             "gate_switches":status.get("gate_switches"),"routes":dict(Counter(r.get("backend") or "unknown" for r in ok)),
             "max_submit_lag_ms":max((r["submit_lag_ms"] for r in records if r["sent"]),default=None),
             "router_logged":len(audit_public),"fatal":fatal}
    summary["tok_s"]=round(summary["output_tokens"]/elapsed,3) if elapsed else None
    for f in ("ttft_ms","e2e_ms","arrival_to_first_ms","arrival_to_done_ms"):
        vs=[r[f] for r in ok]
        summary.update({f+"_mean":round(sum(vs)/len(vs),3) if vs else None,
                        **{f+"_"+name:quantile(vs,p) for name,p in [("p50",.5),("p95",.95),("p99",.99)]}})
    write(phase/"summary.json",summary)
    write(out/"live_stage.json",{"phase":method,"stage":"between","epoch":time.time()})
    return summary,records,telemetry


async def wait_router(client,router,stop):
    for _ in range(240):
        if stop.exists(): raise RuntimeError("operator_stop")
        if router.poll() is not None:
            raise RuntimeError("router_exited")
        try:
            resp=await client.get(BASE+"/status",timeout=1)
            if resp.is_success and resp.json().get("ready"):
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(.5)
    raise RuntimeError("router_start_timeout")

