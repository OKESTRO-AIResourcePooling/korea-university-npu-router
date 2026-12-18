import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "frozen"))
from router_live import Policy, Runtime, create_app, fisher_jenks_split, validate_metrics


def config():
    return json.loads((ROOT / "config/router.json").read_text(encoding="utf-8"))


class Policies(unittest.TestCase):
    def test_rr_then_missing_state_fallback(self):
        p = Policy(config(), 1)
        self.assertEqual([p.rr(2) for _ in range(4)], [0, 1, 0, 1])
        self.assertEqual(p.choose_by_queue([None, None]), (0, "rr_missing_metrics"))
        states = [{"engine_waiting_requests": 2}, {"engine_waiting_requests": 0}]
        self.assertEqual(p.choose_by_queue(states), (1, None))

    def test_gate_hysteresis_and_fisher_jenks(self):
        p = Policy(config(), 1)
        p.recent_e2e.extend([16] * 19)
        self.assertIsNone(p.update_gate())
        p.recent_e2e.append(16)
        self.assertTrue(p.update_gate()["active"])
        p.recent_e2e.extend([12] * 20)
        self.assertIsNone(p.update_gate())
        self.assertTrue(p.active)
        self.assertEqual(p.fj_candidates([10, 11]), [0])
        self.assertEqual(fisher_jenks_split([0, 1, 10, 11]), 5.5)
        p.recent_e2e.extend([9] * 20)
        self.assertFalse(p.update_gate()["active"])

    def test_negative_metrics_are_not_idle(self):
        with self.assertRaises(ValueError):
            validate_metrics({"status":"success","engine_running_requests":-1,
                              "engine_waiting_requests":0,"inflight_prompt_token_lengths":[]})


class Router(unittest.IsolatedAsyncioTestCase):
    async def test_bystander_queue_and_gated_prediction(self):
        class FakePredictor:
            def predict(self, messages, states):
                return [1.0, 11.0]

        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime(config(), tmp, 1)
            runtime.predictor = FakePredictor()
            snapshot_at = time.time()
            runtime.snapshots = [
                {"state":{"engine_running_requests":1,"engine_waiting_requests":3,
                          "inflight_prompt_token_lengths":[]},"fetch_started_epoch":snapshot_at,"fetched_epoch":snapshot_at},
                {"state":{"engine_running_requests":2,"engine_waiting_requests":0,
                          "inflight_prompt_token_lengths":[]},"fetch_started_epoch":snapshot_at,"fetched_epoch":snapshot_at},
            ]
            runtime.policy.reset("bystander")
            try:
                record={}
                self.assertEqual(await runtime.choose([],record),1)
                self.assertFalse(record["prediction_used"])
                runtime.policy.recent_e2e.extend([16]*20)
                record={}
                self.assertEqual(await runtime.choose([],record),0)
                self.assertTrue(record["prediction_used"])
                self.assertEqual(record["candidate_names"],["NPU1"])
            finally:
                runtime.predictor_executor.shutdown(wait=True)
                runtime.log.close()

    async def test_rr_endpoint_and_predictor_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Runtime(config(), tmp, 1)
            runtime.ready = True
            seen = []

            def upstream(req):
                seen.append(req.url.host)
                events = [
                    {"choices":[{"delta":{"content":"OK"},"finish_reason":None}]},
                    {"choices":[{"delta":{},"finish_reason":"stop"}]},
                    {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}
                ]
                payload = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
                return httpx.Response(200, text=payload+"data: [DONE]\n\n",
                                      headers={"content-type":"text/event-stream"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as backend:
                runtime.backend_client = backend
                try:
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(runtime)),
                                                 base_url="http://router.test") as c:
                        self.assertEqual((await c.get("/health")).json(), {"ready":True,"predictor_loaded":False})
                        self.assertEqual((await c.post("/set_algorithm",json={"algorithm":"bystander"})).status_code,409)
                        invalid = await c.post("/set_algorithm",json={"algorithm":"unsupported-policy"})
                        self.assertEqual(invalid.status_code,400)
                        self.assertEqual((await c.post("/v1/chat/completions",json={"messages":[]})).status_code,400)
                        payload={"messages":[{"role":"user","content":"Synthetic"}],"stream":True}
                        for name in ("NPU1","NPU2"):
                            reply=await c.post("/v1/chat/completions",json=payload)
                            self.assertEqual(reply.status_code,200)
                            self.assertEqual(reply.headers["x-selected-device"],name)
                            self.assertIn("data: [DONE]",reply.text)
                    self.assertEqual(seen,["npu1.example.invalid","npu2.example.invalid"])
                finally:
                    runtime.predictor_executor.shutdown(wait=True)
                    runtime.log.close()


@unittest.skipUnless(sys.platform == "win32", "Item 6 CLI uses Windows locking")
class Protocol(unittest.TestCase):
    def test_run_orders_steps_and_does_not_report_failed_measurement(self):
        import item6
        order = []
        check = AsyncMock(side_effect=lambda: order.append("check"))
        prepare = Mock(side_effect=lambda: order.append("prepare"))
        measure = AsyncMock(side_effect=lambda policy: order.append(policy))
        report = Mock(side_effect=lambda: order.append("report"))
        with patch.multiple(item6, check=check, prepare=prepare, measure=measure, report=report):
            asyncio.run(item6.run_pair())
            self.assertEqual(order, ["check", "prepare", "rr", "bystander", "report"])
            report.reset_mock()
            measure.side_effect = RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "failed"):
                asyncio.run(item6.run_pair())
            report.assert_not_called()

    def test_offline_fixture_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            inputs,cfg,work=(root/n for n in ("inputs","config","work"))
            cfg.mkdir()
            for name in ("router","models"):
                shutil.copyfile(ROOT/f"config/{name}.json", cfg/f"{name}.json")
            env=dict(os.environ,BYSTANDER_NPU_CONFIG=str(cfg),BYSTANDER_NPU_INPUTS=str(inputs),
                     BYSTANDER_NPU_WORKDIR=str(work),PYTHONUTF8="1")
            def cli(*args):
                return subprocess.run([sys.executable,*args],cwd=ROOT,env=env,text=True,
                                      encoding="utf-8",capture_output=True,timeout=12)
            prepared=cli("tools/prepare_trace.py","make-offline-fixture","--dir",str(inputs))
            self.assertEqual(prepared.returncode,0,prepared.stdout+prepared.stderr)
            validated=cli("item6.py","validate")
            self.assertEqual(validated.returncode,0,validated.stdout+validated.stderr)
            self.assertIn("INPUT_AND_SETTINGS_OK=240",validated.stdout)
            env.pop("BYSTANDER_NPU_CONFIG")
            validated=cli("item6.py","validate")
            self.assertEqual(validated.returncode,0,validated.stdout+validated.stderr)
            self.assertIn("INPUT_AND_SETTINGS_OK=240",validated.stdout)
            blocked=cli("item6.py","run")
            self.assertEqual(blocked.returncode,2)
            self.assertIn("offline_fixture_not_allowed_for_live_test",blocked.stdout)
            with (inputs/"requests.jsonl").open("a",encoding="utf-8") as f:
                f.write("\n")
            tampered=cli("item6.py","validate")
            self.assertEqual(tampered.returncode,2)
            self.assertIn("frozen_input_hash_mismatch",tampered.stdout)


if __name__ == "__main__":
    unittest.main()

