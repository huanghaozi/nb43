"""Local, opt-in parity test. Never accepts a remote URL or prints keys or chat text."""
import http.client
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import api
import b

HOME = Path("/opt/nb43")
TEXT = "简要介绍一下太阳系的行星。"


def live_worker():
    pid = int(subprocess.check_output(["/usr/bin/systemctl", "show", "-p", "MainPID",
                                       "--value", "nb43.service"]))
    b.require(pid > 1, "nb43.service is not running")
    proc = Path("/proc") / str(pid)
    children = (proc / "task" / str(pid) / "children").read_text().split()
    b.require(len(children) == 1, "Expected a single resident worker")
    child = Path("/proc") / children[0]
    exe = child / "exe"
    spec = b.FILES[b.BIN]
    with exe.open("rb") as f:
        actual = b.sha(f, os.fstat(f.fileno()).st_size)
    print(f"LIVE pid={children[0]} exe={exe.readlink()} sha256={actual}", flush=True)
    b.require(exe.samefile(HOME / b.BIN) and actual == spec["sha256"], "Running binary differs from package")
    env = dict(item.split(b"=", 1) for item in (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
    host = env.get(b"NB43_HOST", b"127.0.0.1")
    b.require(host in (b"127.0.0.1", b"0.0.0.0"), "Compare requires local loopback access")
    return int(env.get(b"NB43_PORT", 8000))


def request(port, data=None, key=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        if data is None:
            client.request("GET", "/health")
        else:
            client.request("POST", "/v1/chat/completions", api.encoded(data),
                           {"Content-Type": "application/json", "Authorization": b"Bearer " + key})
        response = client.getresponse()
        b.require(response.status == 200, f"HTTP {response.status}. Run when the server is idle")
        return json.loads(response.read()), float(response.getheader("X-NB43-Decode-TPS", "0"))
    finally:
        client.close()


def direct():
    # Same executable, weights, T32 and MTP v4 as the live service. Enter
    # greedy_control with the original CLI benchmark context and FP16 KV.
    command = api.worker_command(HOME, 1024, 16)
    env, args = command["env"], command["args"]
    del env["NB_RESIDENT"]
    args[args.index("-b")+1] = "1024"
    args[args.index("-n")+1] = "32"
    with tempfile.NamedTemporaryFile() as file:
        file.write(b.render(TEXT).encode())
        file.flush()
        env["NB_PROMPT"] = file.name
        result = subprocess.run(**command, capture_output=True, check=True, timeout=120)
    match = re.search(rb"^PLAIN n=(\d+).* net=(\d+) tps=([\d.]+)", result.stderr, re.M)
    b.require(match and match[2] == b"32", "Incomplete CLI control")
    return int(match[1]), result.stdout.decode("utf-8", "replace"), float(match[3])


def compare():
    port = live_worker()
    health, _ = request(port)
    b.require(health.get("version") == b.VERSION and not health["busy"], "Expected idle matching service")
    b.require(health["kv_bits"] == 16 or health["short_fp16"] >= 1024, "Enable short FP16 to compare")
    key = Path("/etc/nb43/api-key").read_bytes().strip()
    data = dict(model="nb43", messages=[dict(role="user", content=TEXT)], temperature=0, max_tokens=32)
    cli_rates, rates = [], []
    print("Comparing three serial CLI + service runs, FP16 KV, greedy, 32 tokens. Keep service idle.", flush=True)
    for index in range(3):
        b.require(not request(port)[0]["busy"], "Service busy")
        count, reference, cli = direct()
        start = time.monotonic()
        reply, rate = request(port, data, key)
        elapsed = time.monotonic() - start
        same = (reply["usage"]["prompt_tokens"] == count and reply["usage"]["completion_tokens"] == 32
                and reply["choices"][0]["message"]["content"] == reference)
        print(f"TEST {index+1} same={int(same)} cli_decode={cli:.2f} service_decode={rate:.2f} "
              f"http_total={reply['usage']['completion_tokens']/elapsed:.2f}", flush=True)
        b.require(same and rate > 0 and cli > 0, "Comparison failed. Check journal and output counts")
        cli_rates.append(cli)
        rates.append(rate)
    base, service = statistics.median(cli_rates), statistics.median(rates)
    print(f"COMPARE cli_median={base:.2f} service_median={service:.2f} ratio={service/base:.3f}")
