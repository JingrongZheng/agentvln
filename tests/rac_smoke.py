"""Optional RAC integration check. Real process/bridge, scripted scene and models."""

import asyncio
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from rac_harness.agent_adapter import configuration as validate
from rac_harness.agent_bridge import AgentBridge
from rac_harness.agent_session import AgentProcess, briefing

from agentvln.rac import configuration

from .test_event_monitor import ScriptedBridge, wait


class MockModels(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/systemone":
            body = json.dumps({"answers": {"wake": {"noul": 0.95}}})
        elif self.path == "/v1/chat/completions":
            last = json.loads(data["messages"][-1]["content"][0]["text"][8:])
            frame = last["observation_id"]
            fn = {"name": "stop", "arguments": "{}"}
            if frame == "obs_0":
                fn = {"name": "wait", "arguments": json.dumps(wait(frame).args)}
            call = {"index": 0, "id": "call_" + frame, "type": "function", "function": fn}
            choice = {"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
            body = "data: " + json.dumps({"choices": [choice]}) + "\n\ndata: [DONE]\n\n"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())


def check(root, url, arm):
    path = root / "agent.json"
    path.write_text(json.dumps(configuration(arm, root, "fixture")))
    cfg = validate(SimpleNamespace(agent_config=path))
    bridge = AgentBridge(10, "vln")
    sim = ScriptedBridge()
    instruction = "Navigate to the right."
    prompt = briefing("vln", instruction, sim.budget, stop_radius_m=2)
    logs = root / ("logs-" + arm)
    proc = AgentProcess(
        cfg["command"],
        logs,
        bridge,
        prompt,
        {
            "SOCIALNAV_AGENT_INSTRUCTION": instruction,
            "AGENTVLN_BASE_URL": url + "/v1",
            "AGENTVLN_API_KEY": "",
            "AGENTVLN_JEV_URL": url,
            "PYTHONPATH": os.pathsep.join([str(Path.cwd()), os.environ.get("PYTHONPATH", "")]),
        },
    )
    try:
        while sim.actions[-1:] != [0]:
            req = bridge.requests.get(timeout=8)
            req.finish({"content": asyncio.run(sim(req.name, **req.arguments))})
        proc.process.wait(timeout=5)
    finally:
        proc.close()
        bridge.close()
        if proc.process.returncode:
            print((logs / "agent_stderr.log").read_text())
    trace = next((root / arm).glob("*/events.jsonl"))
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    reason = next(r["result"]["reason"] for r in rows if r["event"] == "result")
    assert reason == ("poll" if arm == "A" else "event")
    assert sim.actions == [4, 4, 0] and rows[-1]["reason"] == "stop"
    assert sum(r["event"] == "vlm_upload" for r in rows) == 2
    print(arm, sim.actions, reason, "OK")


if __name__ == "__main__":
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), MockModels) as server,
        tempfile.TemporaryDirectory() as directory,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            for arm in "ABCD":
                check(Path(directory), f"http://127.0.0.1:{server.server_port}", arm)
        finally:
            server.shutdown()
