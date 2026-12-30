"""Black-box Rust proxy tests. Only local fixtures and disposable state are used."""
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "rust" / "target" / "release" / ("cot-proxy.exe" if os.name == "nt" else "cot-proxy")
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="build Rust release first")
SECRET = "private-test-key-0123456789"
RAW = "Wait, actually the test fixture compares the wrong units. " * 5


@pytest.fixture
def backend():
    requests = []
    gate = threading.Event()

    class Backend(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, payload, code=200):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def events(self, events):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for item in events:
                if item is None:
                    gate.wait(4)
                    continue
                data = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                event = f"event: {item['type']}\r\n" if isinstance(item, dict) and "type" in item else ""
                blob = f"{event}data: {data}\r\n\r\n".encode()
                for i in range(0, len(blob), 7):
                    self.wfile.write(blob[i:i + 7])
                self.wfile.flush()

        def do_GET(self):
            self.reply({"data": [{"id": "test-1"}]})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            requests.append((self.path, data, self.headers))
            if self.path.startswith("/summary"):
                if data["model"] == "delayed-model":
                    gate.wait(3)
                    return
                if "chat_template_kwargs" in data:
                    return self.reply({"error": "unsupported"}, 422)
                if data.get("stream"):
                    return self.events([{"choices": [{"delta": {"content": part}}]}
                                        for part in ["<think>private", "</think>我正在检查", "配置。"]] + ["[DONE]"])
                return self.reply({"choices": [{"message": {"content": "**验证配置**\n我在核对连接参数。"}}]})
            if "fail" in self.path:
                return self.reply({"message": "fixture"}, 429)
            if not data.get("stream"):
                return self.reply(data)
            if "/anthropic/" in self.path:
                return self.events([
                    {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking", "thinking": "初始"}},
                    {"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": RAW}},
                    {"type": "content_block_delta", "index": 2, "delta": {"type": "signature_delta", "signature": "sig-1"}},
                    {"type": "content_block_stop", "index": 2},
                    {"type": "message_stop"},
                ])
            def chunk(**delta):
                return {"id": "id1", "model": "fixture", "choices": [{"index": 0, "delta": delta}]}
            packets = [chunk(role="assistant"), chunk(reasoning_content=RAW)]
            if "burst" in self.path:
                packets = [chunk(role="assistant"), chunk(reasoning=("Wait for the results. " * 100))]
            if "live" in self.path:
                packets.append(None)
            packets += [chunk(reasoning_content="final", content="正文"), chunk(tool_calls=[{"index": 0}]),
                        {"choices": [], "usage": {"total_tokens": 50}}, "[DONE]"]
            self.events(packets)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, gate
    finally:
        gate.set()
        server.shutdown()
        server.server_close()
        thread.join()


@contextlib.contextmanager
def proxy(tmp_path, backend):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, PROXY_HOST="127.0.0.1", PROXY_PORT=str(port),
               UPSTREAM_API_KEY=SECRET, UPSTREAM_OPENAI_URL=backend[0] + "/openai",
               UPSTREAM_ANTHROPIC_URL=backend[0] + "/anthropic", SUMMARIZER_MODE="llm",
               SUMMARIZER_BASE_URL=backend[0] + "/summary", SUMMARIZER_API_KEY="local",
               STATE_FILE=str(tmp_path / "state.json"), SHADOW_CACHE_DB=str(tmp_path / "cache.db"),
               TRACE_LOG_DIR=str(tmp_path / "traces"), CHUNK_IDLE_FLUSH_SEC="0.15", TRACE_ENABLED="true")
    proc = subprocess.Popen([str(BIN)], env=env, cwd=tmp_path, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as client:
            for _ in range(100):
                assert proc.poll() is None
                try:
                    if client.get("/_proxy/health").status_code == 200:
                        break
                except httpx.ConnectError:
                    time.sleep(.05)
            else:
                pytest.fail("proxy did not start")
            yield client
    finally:
        proc.terminate()
        proc.wait(5)


def test_native_stream_and_restart(tmp_path, backend):
    with proxy(tmp_path, backend) as c:
        assert SECRET not in c.get("/_proxy/status").text
        assert c.get("/_proxy/models").json()["models"][0]["id"] == "test-1"
        with c.stream("POST", "/v1/chat/completions?live=1", json={"stream": True, "model": "demo"},
                      headers={"authorization": "Bearer local"}) as response:
            start = time.monotonic()
            lines = response.iter_lines()
            for line in lines:
                if "验证配置" in line:
                    break
            else:
                pytest.fail("no summary")
            assert time.monotonic() - start < 3
            assert c.get("/_proxy/status").json()["active_streams"] == 1
            backend[2].set()
            tail = "".join(lines)
            assert "正文" in tail and "tool_calls" in tail and "[DONE]" in tail and RAW not in tail
        assert backend[1][0][0].endswith("?live=1")
        assert backend[1][0][2]["Authorization"] == f"Bearer {SECRET}"
        trace = c.get("/_proxy/traces").json()["traces"][0]
        assert trace["raw_thinking"] == RAW + "final"
        assert trace["emitted_summary"] == "**验证配置**\n\n我在核对连接参数。\n\n"
        assert c.post("/_proxy/config", json={"thinking_model_override": True, "thinking_model": "forced",
                                              "reasoning_effort_override": "off"}).is_success
    with proxy(tmp_path, backend) as c:
        body = {"messages": [{"role": "assistant", "reasoning": trace["emitted_summary"].replace("\n", " ")}]}
        result = c.post("/openai/v1/chat/completions", json=body).json()
        assert result["messages"][0]["reasoning"] == RAW + "final"
        assert result["model"] == "forced" and result["reasoning_effort"] == "none"
        assert c.get("/_proxy/status").json()["shadow_hits"] == 1
        assert list((tmp_path / "traces").glob("*.jsonl"))


def test_native_anthropic_and_modes(tmp_path, backend):
    with proxy(tmp_path, backend) as c:
        c.post("/_proxy/config", json={"summarizer_mode": "mock"}).raise_for_status()
        r = c.post("/anthropic/v1/messages", json={"stream": True})
        assert RAW not in r.text and "初始" not in r.text
        assert r.text.index("转折") < r.text.index("sig-1") < r.text.index("content_block_stop")
        body = {"messages": [{"role": "assistant", "content": [{"type": "thinking", "signature": "sig-1"}]}]}
        assert c.post("/v1/messages", json=body).json()["messages"][0]["content"][0]["thinking"] == "初始" + RAW
        r = c.post("/v1/chat/completions", json={"stream": True}, headers={"x-cot-proxy-mode": "passthrough"})
        assert RAW in r.text
        assert c.post("/openai/fail", json={}).status_code == 429
        assert c.post("/_proxy/config", json={"summarizer_mode": "llm", "summary_style": "zh_wozai",
                                              "summarizer_model": "other"}).is_success
        assert c.post("/_proxy/test", json={}).json()["output"] == "我在检查配置。"
        assert c.delete("/_proxy/profiles/default").status_code == 400
        profile = {"name": "备用", "api_key": SECRET, "activate": True}
        saved = c.post("/_proxy/profiles", json=profile)
        assert saved.json()["active_profile"] == "备用" and SECRET not in saved.text
        assert c.post("/_proxy/profiles/default/activate").is_success
        assert c.delete("/_proxy/profiles/备用").is_success



def test_native_timeout_and_chunk_batch(tmp_path, backend):
    with proxy(tmp_path, backend) as c:
        c.post("/_proxy/config", json={"summarizer_model": "delayed-model",
                                      "final_flush_timeout_sec": .25}).raise_for_status()
        try:
            start = time.monotonic()
            response = c.post("/v1/chat/completions", json={"stream": True})
            assert time.monotonic() - start < 2.5
            assert "正文" in response.text and "[DONE]" in response.text and RAW not in response.text
        finally:
            backend[2].set()
        c.post("/_proxy/config", json={"summarizer_mode": "mock", "chunk_min_chars": 50,
                                      "chunk_soft_chars": 80, "chunk_hard_chars": 150}).raise_for_status()
        response = c.post("/v1/chat/completions?burst=1", json={"stream": True})
        assert "转折" in response.text and "Wait for" not in response.text
        trace = c.get("/_proxy/traces?limit=1").json()["traces"][0]
        assert trace["coalesced_merges"] > 0 and trace["chunks_summarized"] >= 1
        assert trace["emitted_summary"].endswith("\n\n")
        assert trace["raw_thinking"] == "Wait for the results. " * 100 + "final"
