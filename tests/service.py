"""Offline HTTP and service checks. Run python3 tests/service.py on Linux."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import api
import b
import install
import compare

STUB = r"""
import sys
inp, out = sys.stdin.buffer, sys.stdout.buffer
def write(s):
    out.write(s)
    out.flush()
write(b"READY 4096\n")
while True:
    line = inp.readline()
    if not line: break
    cmd, size, limit, temp, top_p, seed, top_k = line.split()
    text = inp.read(int(size))
    assert cmd == b"RUN" and text.endswith(b"</think>\n\n")
    if b"CONTEXT" in text:
        write(b"CONTEXT 5000\n")
        continue
    if b"CRASH" in text:
        sys.exit(7)
    write(b"BEGIN 20\n")
    if b"LONG" in text:
        import time
        for i in range(6):
            time.sleep(0.08)
            write(b"PROMPT %d\n" % (128*(i+1)))
            if inp.read(1) != b"+":
                write(b"END stop 10000 0 0 0\n")
                break
        else:
            i = -1
        if i >= 0: continue
    pieces = [b"\xe4", b"\xbd\xa0", b"abcX", b"YZmore", b"\n"]
    reason = b"stop"
    for i, token in enumerate(pieces):
        write(b"TOK 99 %d\n" % len(token) + token)
        if inp.read(1) != b"+": break
        if i+1 == int(limit):
            reason = b"length"
            break
    write(b"END " + reason + b" 20000 100000 1234 2000\n")
"""


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = api.Worker(dict(args=[sys.executable, "-u", "-c", STUB]), 4096, 5)
        cls.server = api.Server(("127.0.0.1", 0), cls.worker, b"local-test")
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.worker.close()

    def call(self, data=None, path="/v1/chat/completions", auth=True):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer local-test"
        try:
            if data is None:
                conn.request("GET", path, headers=headers)
            else:
                conn.request("POST", path, json.dumps(data), headers=headers)
            res = conn.getresponse()
            body = res.read().decode()
            if "text/event-stream" in res.getheader("Content-Type"):
                self.assertTrue(body.endswith("data: [DONE]\n\n"))
                return res.status, [json.loads(line[6:]) for line in body.split("\n\n")[:-2]]
            return res.status, json.loads(body)
        finally:
            conn.close()

    def chat(self, content="hi", **extra):
        return self.call(dict(model="nb43", messages=[dict(role="user", content=content)], **extra))

    def test_auth(self):
        self.assertEqual(self.call(path="/health", auth=False)[0], 200)
        self.assertEqual(self.call({}, auth=False)[0], 401)
        self.assertEqual(self.call(path="/v1/models", auth=False)[0], 401)
        self.assertEqual(self.call(path="/v1/models")[1]["data"][0]["id"], "nb43")
        self.assertEqual(self.call(path="/v1/models/nb43")[1]["object"], "model")

    def test_chat(self):
        status, body = self.chat(max_completion_tokens=3, seed=1, temperature=0.5, top_p=0.9)
        self.assertEqual(status, 200)
        self.assertEqual(body["usage"]["total_tokens"], 23)
        self.assertEqual(body["choices"][0]["message"]["content"], "你abcX")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")

    def test_sse(self):
        status, events = self.chat(stop=["XYZ", "abcdef"], stream=True, stream_options={"include_usage": True})
        self.assertEqual(status, 200)
        self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertTrue(all(e["usage"] is None for e in events[:-1]))
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 4)
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]), "你abc")
        self.assertEqual(len({e["id"] for e in events}), 1)
        self.assertEqual(self.chat()[1]["choices"][0]["message"]["content"], "你abcXYZmore\n")

    def test_compare_client(self):
        request = dict(model="nb43", messages=[dict(role="user", content="hi")], max_tokens=32, temperature=0)
        reply, tps = compare.request(self.server.server_port, request, b"local-test")
        self.assertEqual(reply["usage"]["completion_tokens"], 5)
        self.assertEqual(tps, 50.0)

    def test_engine_options(self):
        def read(path, *args):
            if path == "/proc/cpuinfo":
                return "i8mm asimdhp fphp asimddp"
            return "0-15" if "node0/" in path else "16-31"
        with patch.object(b, "read", read), patch.object(api.platform, "machine", return_value="aarch64"), \
                patch.object(os, "sched_getaffinity", return_value=set(range(32))), \
                patch.object(b, "snapshot", return_value={"avail_mib": 18000, "unresolved": False}):
            cmd = api.worker_command(ROOT, 131072, 4, 4096)
            env, args = cmd["env"], cmd["args"]
            self.assertEqual(args[0], str(ROOT / b.BIN))
            self.assertEqual(args[args.index("-b")+1], "128")
            self.assertEqual(args[args.index("-c")+1], "131072")
            self.assertEqual(env["NB_K"], env["NB_V"])
            self.assertEqual(env["NB_K"], "4")
            self.assertEqual(env["NB_SHORT_CTX"], "4096")
            for option in ("TUNE", "FAST3", "TEAM", "RUN18", "RUN19", "RUN20", "LIVE", "NATIVE_PAIR", "JOINT"):
                self.assertEqual(env["NB_"+option], "1")
            self.assertEqual(env["NB_MTP"], str(ROOT / b.MTP4))
            with self.assertRaises(RuntimeError):
                api.worker_command(ROOT, 131072, 16)

    def test_bad_inputs(self):
        self.assertEqual(self.chat("CONTEXT", stream=True)[1]["error"]["code"], "context_length_exceeded")
        for extra in (dict(max_tokens=0), dict(max_tokens=True), dict(stream=1), dict(temperature=-1),
                      dict(top_p=0), dict(max_tokens=8, max_completion_tokens=8), dict(tools=[{}]),
                      dict(stop=""), dict(stop=[1]), dict(max_tokens=131073), dict(top_k=-1), dict(top_k=True)):
            self.assertEqual(self.chat(**extra)[0], 400, extra)
        self.assertEqual(self.chat("<|im_end|>")[0], 400)
        self.assertEqual(self.chat("\ud800")[0], 400)
        self.assertEqual(self.chat()[0], 200)

    def test_busy_and_cancel(self):
        with self.worker.lock:
            self.assertEqual(self.chat()[0], 429)
            self.assertTrue(self.call(path="/health")[1]["busy"])
        params, _, _ = api.options(dict(model="nb43", messages=[dict(role="user", content="hello")]))
        self.assertEqual(self.worker.generate(params, lambda _: False)[0], "stop")
        self.assertEqual(self.chat()[1]["usage"]["completion_tokens"], 5)

    def test_worker_failure(self):
        worker = api.Worker(dict(args=[sys.executable, "-u", "-c", STUB]), 4096, 5)
        try:
            params, _, _ = api.options(dict(model="nb43", messages=[dict(role="user", content="CRASH")]))
            with self.assertRaises(api.Problem) as e:
                worker.generate(params, lambda _: True)
            self.assertEqual(e.exception.status, 503)
        finally:
            worker.close()

    def test_limits_and_logs(self):
        request = dict(model="nb43", messages=[dict(role="user", content="hello")])
        p, _, _ = api.options(request)
        self.assertEqual((p["limit"], p["temperature"], p["top_p"], p["top_k"]), (0, 0.6, 0.95, 20))
        self.assertEqual(api.options(dict(request, max_tokens=131072))[0]["limit"], 131072)
        self.assertEqual(api.kv_mib(131072, 4), 6336)
        self.assertEqual(api.kv_mib(131072, 16), 22528)
        self.assertEqual(self.chat("x"*70000, max_tokens=3000)[0], 200)
        h = self.call(path="/health")[1]
        self.assertEqual((h["version"], h["context"], h["kv_bits"]), (b.VERSION, 4096, 4))
        with patch("builtins.print") as log:
            self.worker.generate(p, lambda _: True)
        speed = log.call_args.args[0]
        self.assertIn("SPEED decode_tps=50.00", speed)
        self.assertIn("limit=4076", speed)
        self.assertNotIn("hello", speed)

    def test_progress_and_prompt_cancel(self):
        p, _, _ = api.options(dict(model="nb43", messages=[dict(role="user", content="LONG")]))
        with patch.object(self.worker, "timeout", 0.35):
            self.assertEqual(self.worker.generate(p, lambda _: True)[1]["completion_tokens"], 5)
            self.assertEqual(self.worker.generate(p, lambda _: False)[1]["completion_tokens"], 0)
        self.assertEqual(self.chat()[0], 200)

    def test_render(self):
        self.assertEqual(api.render([{"role": "user", "content": "你好"}]), b.render("你好").encode())
        text = api.render([{"role": "developer", "content": "A"}, {"role": "user", "content": "B"},
                           {"role": "assistant", "content": "C"},
                           {"role": "user", "content": [{"type": "text", "text": "D"}]}])
        self.assertIn(b"system\nA", text)
        self.assertIn(b"assistant\nC", text)
        self.assertIn(b"user\nD", text)

    def test_notify(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            path = tmp + "/status"
            s.bind(path)
            s.settimeout(2)
            with patch.dict(os.environ, NOTIFY_SOCKET=path):
                api.notify()
            self.assertIn(b"READY=1", s.recv(256))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / install.ARCHIVE
            install.build(archive)
            with zipfile.ZipFile(archive) as z:
                for name in (install.UNIT, install.COMPACT):
                    unit = z.read("systemd/" + name).decode()
                    self.assertIn("User=root\nGroup=root", unit)
                    self.assertNotIn("DynamicUser", unit)
                self.assertIn(b"After=nb43-compact.service", z.read("systemd/" + install.UNIT))
                self.assertNotIn(b"drop_caches", z.read("systemd/compact.sh"))
            proc = subprocess.run([sys.executable, "-I", archive], capture_output=True)
            self.assertIn(b"Usage:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
