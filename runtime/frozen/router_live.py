from pathlib import Path as _LivePath
import os as _live_os
_live_output = _live_os.environ.get("ORCHESTRO_LIVE_DISPATCH", "")
"""Local two-NPU experiment router. Importing this module never loads a model.

Candidate filtering, queue selection and the latency gate are adapted from
BYSTANDER proxy/proxy_server.py, commit f5c626823f02dbe26d829e29819a3b682c0f66e6.
Unlike the original GPU-type pools, each physical NPU is an independent candidate.
"""

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import time
import uuid


def fisher_jenks_split(data):
    """Original 2-class GVF search; constant observations return their value."""
    values = sorted(data)
    count = len(values)
    if count < 2:
        return values[0] if values else 0.0
    mean = sum(values) / count
    total_variance = sum((value - mean) ** 2 for value in values) / count
    if total_variance == 0:
        return values[0]
    best_gvf, split = -1.0, values[count // 2]
    for index in range(1, count):
        if values[index] == values[index - 1]:
            continue
        left, right = values[:index], values[index:]
        left_mean, right_mean = sum(left) / len(left), sum(right) / len(right)
        within = (sum((x - left_mean) ** 2 for x in left)
                  + sum((x - right_mean) ** 2 for x in right)) / count
        gvf = 1.0 - within / total_variance
        if gvf > best_gvf:
            best_gvf = gvf
            split = (values[index - 1] + values[index]) / 2.0
    return split


class Policy:
    def __init__(self, config, seed):
        self.config = config
        self.seed = seed
        self.reset(config.get("algorithm", "rr"))

    def reset(self, algorithm, seed=None):
        if algorithm not in ("rr", "bystander"):
            raise ValueError("algorithm must be rr or bystander")
        if seed is not None:
            self.seed = seed
        self.algorithm = algorithm
        self.rng = random.Random(self.seed)
        self.rr_index = 0
        self.active = False
        self.recent_e2e = deque(maxlen=self.config["slm_window_size"])
        self.gaps = deque(maxlen=self.config["fj_window_size"])
        self.threshold = self.config["fj_default_threshold_seconds"]
        self.switches = 0
        self.decisions = self.active_decisions = self.predictions = 0
        self.transition_history = []

    def update_gate(self):
        if len(self.recent_e2e) < self.recent_e2e.maxlen:
            return None
        mean = sum(self.recent_e2e) / len(self.recent_e2e)
        old = self.active
        if not old and mean > self.config["slm_activation_threshold_seconds"]:
            self.active = True
        elif old and mean < self.config["slm_deactivation_threshold_seconds"]:
            self.active = False
        if self.active == old:
            return None
        self.switches += 1
        reset = self.config["fj_window_reset_on_mode_change"]
        if reset:
            self.gaps.clear()
            self.threshold = self.config["fj_default_threshold_seconds"]
        transition = {"epoch": time.time(), "active": self.active,
                      "recent_mean_backend_e2e_seconds": mean, "fj_reset": reset}
        self.transition_history.append(transition)
        return transition

    def rr(self, size):
        selected = self.rr_index % size
        self.rr_index += 1
        return selected

    def choose_by_queue(self, states, candidates=None):
        """Internal BYSTANDER decision: prefer fewer waiting requests."""
        candidates = range(len(states)) if candidates is None else candidates
        valid = [index for index in candidates if states[index] is not None]
        if not valid:
            return self.rr(len(states)), "rr_missing_metrics"
        def queue(index):
            return states[index]["engine_waiting_requests"]
        minimum = min(queue(index) for index in valid)
        return self.rng.choice([index for index in valid if queue(index) == minimum]), None

    def fj_candidates(self, predictions):
        best = min(range(len(predictions)), key=predictions.__getitem__)
        gaps = {index: prediction - predictions[best]
                for index, prediction in enumerate(predictions) if index != best}
        self.gaps.extend(gaps.values())
        if len(self.gaps) >= self.config["fj_min_samples"]:
            self.threshold = fisher_jenks_split(self.gaps)
        candidates = [best] + [index for index, gap in gaps.items() if gap <= self.threshold]
        return candidates


def validate_metrics(payload):
    """Missing/invalid metrics remain unavailable, never an artificial empty queue."""
    if payload.get("status") != "success":
        raise ValueError("metrics status is not success")
    state = {}
    for key in ("engine_running_requests", "engine_waiting_requests"):
        value = float(payload[key])
        if isinstance(payload[key], bool) or not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError("invalid queue metric: " + key)
        state[key] = int(value)
    lengths = payload["inflight_prompt_token_lengths"]
    if not isinstance(lengths, list):
        raise ValueError("inflight_prompt_token_lengths must be a list")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or x < 0 or int(x) != x for x in lengths):
        raise ValueError("invalid inflight prompt length")
    state["inflight_prompt_token_lengths"] = list(lengths)
    return state


class SSEInspection:
    """Observe vLLM SSE without changing or retaining response text."""
    def __init__(self):
        self.pending = b""
        self.first_token_epoch = None
        self.done = False
        self.usage = None
        self.finish_reasons = []
        self.error = None

    def feed(self, chunk):
        self.pending += chunk
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            self._line(line.strip())

    def finish(self):
        if self.pending:
            self._line(self.pending.strip())
            self.pending = b""

    def completion_error(self, http_status):
        """Match the experiment client's HTTP/token/DONE/usage success contract."""
        if self.error is not None:
            return self.error
        if http_status != 200:
            return "unexpected_http_status"
        if self.first_token_epoch is None:
            return "missing_first_token"
        if not self.done:
            return "missing_sse_done"
        tokens = self.usage.get("completion_tokens", 0) if isinstance(self.usage, dict) else 0
        if not isinstance(tokens, (int, float)) or not math.isfinite(tokens) or tokens <= 0:
            return "missing_nonzero_completion_usage"
        return None

    def _line(self, line):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.done = True
            return
        try:
            item = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            self.error = "invalid_sse_json"
            return
        if item.get("error") is not None:
            self.error = "upstream_sse_error"
        if item.get("usage"):
            self.usage = item["usage"]
        for choice in item.get("choices", []):
            delta = choice.get("delta", {})
            if self.first_token_epoch is None and (
                delta.get("content") or delta.get("reasoning_content")):
                self.first_token_epoch = time.time()
            reason = choice.get("finish_reason")
            if reason is not None:
                self.finish_reasons.append(reason)


class Predictor:
    def __init__(self, model_path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from features import FEATURE_VERSION, TARGET_TRANSFORM, decode_latency, make_features
        self.torch = torch
        self.make_features, self.decode_latency = make_features, decode_latency
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        if (self.model.config.num_labels != 1
                or getattr(self.model.config, "bystander_feature_version", None) != FEATURE_VERSION
                or getattr(self.model.config, "bystander_target_transform", None) != TARGET_TRANSFORM):
            raise ValueError("Model is not the matching single-NPU scalar predictor")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.max_length = getattr(self.model.config, "bystander_max_length", 512)
        self.model_path = str(model_path)
        warm_state = {"engine_running_requests": 0, "engine_waiting_requests": 0,
                      "inflight_prompt_token_lengths": []}
        self.predict([{"role": "user", "content": "Warmup"}], [warm_state, warm_state])

    def predict(self, messages, states):
        inputs = self.tokenizer([self.make_features(messages, state) for state in states],
                                padding=True, truncation=True, pad_to_multiple_of=8,
                                max_length=self.max_length, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            values = self.model(**inputs).logits[:, 0].detach().cpu().tolist()
        predictions = [self.decode_latency(value) for value in values]
        if len(predictions) != len(states) or any(not math.isfinite(x) for x in predictions):
            raise ValueError("non-finite or incomplete SLM predictions")
        return predictions


def validate_device_model_map(mapping, names):
    if len(names) != len(set(names)):
        raise ValueError("Backend names must be unique")
    if not isinstance(mapping, dict) or set(mapping) != set(names):
        raise ValueError("Device model map must contain exactly the configured backend names")
    if any(not isinstance(path, str) or not path.strip() for path in mapping.values()):
        raise ValueError("Each device model path must be a nonempty string")
    return {name: mapping[name] for name in names}


def load_device_model_map(path, names):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate device model name: " + key)
            result[key] = value
        return result
    mapping = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    return validate_device_model_map(mapping, names)


def model_artifact_shas(model_path):
    path = Path(model_path)
    if not path.is_dir():
        raise ValueError("Device model directory does not exist: " + str(path))
    files = {}
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest = hashlib.sha256()
            with item.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[item.relative_to(path).as_posix()] = digest.hexdigest()
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"path": str(path.resolve()), "directory_sha256": hashlib.sha256(manifest).hexdigest(),
            "files_sha256": files}


class DevicePredictor:
    """One scalar model per backend; output order follows the configured candidates."""
    def __init__(self, names, mapping):
        self.names = list(names)
        self.model_paths = validate_device_model_map(mapping, self.names)
        self.model_artifacts = {name: model_artifact_shas(self.model_paths[name]) for name in self.names}
        self.predictors = {name: Predictor(self.model_paths[name]) for name in self.names}
        self.device = {name: self.predictors[name].device for name in self.names}
        self.max_length = {name: self.predictors[name].max_length for name in self.names}

    def predict(self, messages, states):
        if len(states) != len(self.names):
            raise ValueError("Device states must match the configured candidates")
        predictions = []
        for name, state in zip(self.names, states):
            values = self.predictors[name].predict(messages, [state])
            if len(values) != 1 or not math.isfinite(values[0]):
                raise ValueError("non-finite or incomplete device SLM prediction")
            predictions.append(values[0])
        return predictions


class Runtime:
    def __init__(self, config, output_dir, seed, device_model_map=None):
        config = dict(config)
        self.config = config
        self.policy = Policy(config, seed)
        self.names = [backend["name"] for backend in config["backends"]]
        self.device_model_map = (validate_device_model_map(device_model_map, self.names)
                                 if device_model_map is not None else None)
        if self.device_model_map is not None:
            self.config["device_model_map"] = self.device_model_map
        self.snapshots = [None] * len(self.names)
        self.last_metrics_errors = [None] * len(self.names)
        self.metrics_failures = [0] * len(self.names)
        self.predictor = None
        self.gpu_lock = asyncio.Lock()
        # Cancellation cannot release the GPU to a concurrent model forward:
        # an already-running thread completes before the next forward starts.
        self.predictor_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="npu_slm")
        self.active_requests = 0
        self.successes = self.failures = self.cancellations = 0
        self.run_id = "startup"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log = (self.output_dir / "routing_requests.jsonl").open("a", encoding="utf-8", buffering=1)
        self.ready = False

    async def start(self):
        import httpx
        self.backend_client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.config["backend_read_timeout_seconds"], connect=15.0),
            limits=httpx.Limits(max_connections=1024, max_keepalive_connections=128))
        self.metrics_client = httpx.AsyncClient(
            timeout=self.config["metrics_timeout_seconds"],
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4))
        if self.device_model_map is not None:
            self.predictor = await asyncio.get_running_loop().run_in_executor(
                self.predictor_executor, DevicePredictor, self.names, self.device_model_map)
        await self.poll_once()
        self.poll_task = asyncio.create_task(self.poll_loop())
        self.ready = True
        (self.output_dir / "router_startup.json").write_text(json.dumps({
            "epoch": time.time(), "config": self.config,
            "seed": self.policy.seed,
            "device_model_map": self.device_model_map,
            "device_model_artifacts": (self.predictor.model_artifacts
                                       if self.device_model_map is not None else None),
            "predictor_device": self.predictor.device if self.predictor else None,
            "predictor_max_length": self.predictor.max_length if self.predictor else None,
            "gate_e2e_origin": "backend dispatch to upstream completion, excluding predictor",
            "request_body_logged": False, "response_body_logged": False,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    async def stop(self):
        self.ready = False
        self.poll_task.cancel()
        with suppress(asyncio.CancelledError):
            await self.poll_task
        await self.backend_client.aclose()
        await self.metrics_client.aclose()
        await asyncio.to_thread(self.predictor_executor.shutdown, wait=True, cancel_futures=True)
        self.log.close()

    async def poll_once(self):
        async def fetch(index, backend):
            start = time.time()
            try:
                response = await self.metrics_client.get(backend["base_url"] + "/metrics?format=json")
                response.raise_for_status()
                state = validate_metrics(response.json())
                self.snapshots[index] = {"state": state, "fetch_started_epoch": start,
                                         "fetched_epoch": time.time()}
                self.last_metrics_errors[index] = None
            except Exception as error:
                self.last_metrics_errors[index] = type(error).__name__
                self.metrics_failures[index] += 1
        await asyncio.gather(*(fetch(index, backend)
                               for index, backend in enumerate(self.config["backends"])))

    async def poll_loop(self):
        while True:
            await asyncio.sleep(self.config["metrics_poll_seconds"])
            await self.poll_once()

    def state_view(self):
        now = time.time()
        states, metadata = [], []
        for index, snapshot in enumerate(self.snapshots):
            age = now - snapshot["fetch_started_epoch"] if snapshot else None
            valid = snapshot is not None and age <= self.config["metrics_max_age_seconds"]
            states.append(snapshot["state"] if valid else None)
            metadata.append({"name": self.names[index], "age_seconds": age, "valid": valid,
                             "fetch_started_epoch": snapshot["fetch_started_epoch"] if snapshot else None,
                             "fetched_epoch": snapshot["fetched_epoch"] if snapshot else None,
                             "state": snapshot["state"] if snapshot else None,
                             "last_error": self.last_metrics_errors[index]})
        return states, metadata

    async def choose(self, messages, record):
        transition = self.policy.update_gate() if self.policy.algorithm == "bystander" else None
        states, record["states_at_decision"] = self.state_view()
        record.update({"algorithm": self.policy.algorithm, "gate_active": self.policy.active,
                       "gate_transition": transition, "prediction_used": False,
                       "predictions_seconds": None, "candidate_names": self.names[:],
                       "fj_threshold_seconds": self.policy.threshold,
                       "prediction_queue_epoch": None, "prediction_start_epoch": None,
                       "prediction_end_epoch": None, "fallback": None})
        self.policy.decisions += 1
        self.policy.active_decisions += int(self.policy.active)
        if self.policy.algorithm == "rr":
            return self.policy.rr(len(states))
        if not self.policy.active:
            selected, record["fallback"] = self.policy.choose_by_queue(states)
            return selected
        if self.predictor is None or any(state is None for state in states):
            selected, _ = self.policy.choose_by_queue(states)
            record["fallback"] = "missing_model_or_stale_metrics"
            return selected
        record["prediction_queue_epoch"] = time.time()
        try:
            async with self.gpu_lock:
                states, record["states_at_prediction"] = self.state_view()
                if any(state is None for state in states):
                    selected, _ = self.policy.choose_by_queue(states)
                    record["fallback"] = "stale_metrics_after_prediction_queue"
                    return selected
                record["prediction_start_epoch"] = time.time()
                predictions = await asyncio.get_running_loop().run_in_executor(
                    self.predictor_executor, self.predictor.predict, messages, states)
                record["prediction_end_epoch"] = time.time()
            record["predictions_seconds"] = dict(zip(self.names, predictions))
            current_states, record["states_after_prediction"] = self.state_view()
            if any(time.time() - meta["fetch_started_epoch"] > self.config["metrics_max_age_seconds"]
                   for meta in record["states_at_prediction"]):
                selected, _ = self.policy.choose_by_queue(current_states)
                record["fallback"] = "prediction_state_expired"
                return selected
            candidates = self.policy.fj_candidates(predictions)
            record.update({"prediction_used": True,
                           "candidate_names": [self.names[index] for index in candidates],
                           "fj_threshold_seconds": self.policy.threshold,
                           "fj_gap_buffer_size": len(self.policy.gaps)})
            self.policy.predictions += 1
            selected, record["fallback"] = self.policy.choose_by_queue(current_states, candidates)
            return selected
        except Exception as error:
            record["prediction_end_epoch"] = time.time()
            states, record["states_after_prediction"] = self.state_view()
            selected, _ = self.policy.choose_by_queue(states)
            record["fallback"] = "prediction_error_" + type(error).__name__
            return selected

    def status(self):
        _, metadata = self.state_view()
        return {"ready": self.ready, "run_id": self.run_id, "algorithm": self.policy.algorithm,
                "active_requests": self.active_requests, "successes": self.successes,
                "failures": self.failures, "cancellations": self.cancellations,
                "gate_active": self.policy.active, "gate_switches": self.policy.switches,
                "gate_active_decision_ratio": (self.policy.active_decisions / self.policy.decisions
                                                if self.policy.decisions else 0.0),
                "decisions": self.policy.decisions, "predictions_used": self.policy.predictions,
                "recent_backend_e2e_seconds": list(self.policy.recent_e2e),
                "fj_threshold_seconds": self.policy.threshold, "fj_gap_buffer": list(self.policy.gaps),
                "gate_transitions": self.policy.transition_history,
                "predictor_loaded": self.predictor is not None, "metrics": metadata,
                "metrics_failures": dict(zip(self.names, self.metrics_failures))}


def create_app(runtime):
    import anyio
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from starlette.background import BackgroundTask

    @asynccontextmanager
    async def lifespan(app):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return JSONResponse({"ready": runtime.ready,
                             "predictor_loaded": runtime.predictor is not None},
                            status_code=200 if runtime.ready else 503)

    @app.get("/status")
    async def status():
        return runtime.status()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": runtime.config["model_id"], "object": "model"}]}

    @app.post("/set_algorithm")
    async def set_algorithm(request: Request):
        settings = await request.json()
        if runtime.active_requests:
            raise HTTPException(409, "Drain active requests before resetting a policy")
        algorithm = settings.get("algorithm")
        if algorithm == "bystander" and runtime.predictor is None:
            raise HTTPException(409, "Start router with --device-model-map before using BYSTANDER")
        try:
            runtime.policy.reset(algorithm, settings.get("seed"))
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        runtime.run_id = str(settings.get("run_id", algorithm))
        runtime.successes = runtime.failures = runtime.cancellations = 0
        return runtime.status()

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        arrival = time.time()
        runtime.active_requests += 1
        record = {"request_id": request.headers.get("x-request-id", uuid.uuid4().hex),
                  "run_id": runtime.run_id, "arrival_epoch": arrival,
                  "first_token_epoch": None, "dispatch_epoch": None,
                  "http_status": None, "success": False, "cancelled": False}
        finalized = False
        upstream = None

        async def finalize():
            nonlocal finalized
            if finalized:
                return
            finalized = True
            record["done_epoch"] = time.time()
            record["router_e2e_seconds"] = record["done_epoch"] - arrival
            if record["dispatch_epoch"] is not None:
                record["backend_e2e_seconds"] = record["done_epoch"] - record["dispatch_epoch"]
                record["router_pre_dispatch_seconds"] = record["dispatch_epoch"] - arrival
            if (record.get("prediction_start_epoch") is not None
                    and record.get("prediction_end_epoch") is not None):
                record["prediction_queue_seconds"] = (record["prediction_start_epoch"]
                                                       - record["prediction_queue_epoch"])
                record["prediction_seconds"] = (record["prediction_end_epoch"]
                                                 - record["prediction_start_epoch"])
            if record["first_token_epoch"] is not None:
                record["router_ttft_seconds"] = record["first_token_epoch"] - arrival
            if record["success"]:
                runtime.successes += 1
                if record.get("algorithm") == "bystander":
                    runtime.policy.recent_e2e.append(record["backend_e2e_seconds"])
            elif record["cancelled"]:
                runtime.cancellations += 1
            else:
                runtime.failures += 1
            runtime.active_requests -= 1
            runtime.log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        try:
            body = await request.json()
            if not isinstance(body.get("messages"), list) or not body["messages"]:
                raise HTTPException(400, "messages must be a non-empty list")
            body.setdefault("model", runtime.config["model_id"])
            record["stream"] = bool(body.get("stream", False))
            record["parse_done_epoch"] = time.time()
            selected = await runtime.choose(body["messages"], record)
            record["selected_device"] = runtime.names[selected]
            record["dispatch_epoch"] = time.time()
            try:
                event = {k: record.get(k) for k in ("request_id", "algorithm", "selected_device", "dispatch_epoch",
                    "prediction_used", "predictions_seconds", "candidate_names")}
                if _live_output:
                    with _LivePath(_live_output).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n")
            except (OSError, ValueError):
                pass
            backend = runtime.config["backends"][selected]
            upstream_request = runtime.backend_client.build_request(
                "POST", backend["base_url"] + "/v1/chat/completions", json=body,
                headers={"x-request-id": record["request_id"]})
            upstream = await runtime.backend_client.send(upstream_request, stream=True)
            record["http_status"] = upstream.status_code
            record["upstream_headers_epoch"] = time.time()
            if not record["stream"] or upstream.status_code >= 400:
                content = await upstream.aread()
                await upstream.aclose()
                record["success"] = 200 <= upstream.status_code < 300
                if record["success"]:
                    response_body = json.loads(content)
                    record["success"] = not response_body.get("error")
                    record["usage"] = response_body.get("usage")
                    record["finish_reasons"] = [choice.get("finish_reason")
                                                 for choice in response_body.get("choices", [])]
                await finalize()
                return Response(content, status_code=upstream.status_code,
                                media_type=upstream.headers.get("content-type", "application/json"))

            async def relay():
                inspection = SSEInspection()
                try:
                    async for chunk in upstream.aiter_bytes():
                        inspection.feed(chunk)
                        yield chunk
                    inspection.finish()
                    error = inspection.completion_error(upstream.status_code)
                    record.update({"success": error is None, "error": error})
                except asyncio.CancelledError:
                    record["cancelled"] = True
                    raise
                except Exception as error:
                    record["error"] = "stream_" + type(error).__name__
                    yield b'data: {"error":{"message":"upstream stream interrupted","type":"router_stream_error"}}\n\n'
                finally:
                    record.update({"sse_done": inspection.done,
                                   "first_token_epoch": inspection.first_token_epoch,
                                   "usage": inspection.usage,
                                   "finish_reasons": inspection.finish_reasons})
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()
                        await finalize()

            return StreamingResponse(relay(), status_code=upstream.status_code,
                                     media_type="text/event-stream",
                                     headers={"x-request-id": record["request_id"],
                                              "x-selected-device": record["selected_device"]},
                                     background=BackgroundTask(finalize))
        except asyncio.CancelledError:
            record["cancelled"] = True
            with anyio.CancelScope(shield=True):
                if upstream is not None:
                    await upstream.aclose()
                await finalize()
            raise
        except HTTPException:
            await finalize()
            raise
        except Exception as error:
            record["success"] = False
            record["error"] = type(error).__name__
            if upstream is not None:
                await upstream.aclose()
            await finalize()
            raise HTTPException(502, "Router or upstream request failed: " + type(error).__name__) from error

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "config" / "router.json")
    parser.add_argument("--device-model-map", type=Path,
                        help="JSON object mapping each configured backend name to its scalar model directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--seed", type=int, default=43)
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    for backend in config["backends"]:
        backend["base_url"] = backend["base_url"].rstrip("/")
    device_model_map = (load_device_model_map(arguments.device_model_map,
                        [backend["name"] for backend in config["backends"]])
                        if arguments.device_model_map else None)
    runtime = Runtime(config, arguments.output_dir, arguments.seed, device_model_map)
    import uvicorn
    uvicorn.run(create_app(runtime), host="127.0.0.1", port=arguments.port,
                access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
