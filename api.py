"""Local OpenAI-compatible chat API for one resident NB43 worker."""
import codecs
import hmac
import ipaddress
import json
import os
from pathlib import Path
import platform
import secrets
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import b

MODEL = dict(id="nb43", object="model", owned_by="local", created=0)
MAX_BODY = 16 * 1024 * 1024
MAX_CONTEXT = 131072
TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20


class Problem(Exception):
    def __init__(self, message, status=400, code="invalid_request_error"):
        super().__init__(message)
        self.status, self.code = status, code

    def body(self):
        category = self.code if self.status != 400 else "invalid_request_error"
        return {"error": dict(message=str(self), type=category, param=None, code=self.code)}


def require(ok, message):
    if not ok:
        raise Problem(message)


def render(messages):
    require(isinstance(messages, list) and 0 < len(messages) <= 32768, "Expected 1 to 32768 messages")
    chunks = []
    for message in messages:
        require(isinstance(message, dict) and not set(message) - {"role", "content"},
                "Expected a message with role and content only")
        role, content = message.get("role"), message.get("content")
        require(role in ("user", "system", "developer", "assistant"), "Unsupported message role")
        if isinstance(content, list):
            require(all(isinstance(part, dict) and part.get("type") == "text"
                        and isinstance(part.get("text"), str) for part in content), "Text content only")
            content = "".join(part["text"] for part in content)
        require(isinstance(content, str) and content.strip() and "<|" not in content and "\0" not in content,
                "Expected nonempty text without NUL or special token delimiters")
        if role == "developer":
            role = "system"
        chunks.append("<|im_start|>" + role + "\n" + content + "<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt = "".join(chunks).encode("utf-8")
    require(len(prompt) <= 8 * 1024 * 1024, "Rendered input exceeds 8 MiB")
    return prompt


def options(data):
    require(isinstance(data, dict), "Expected a JSON object")
    d = {k: v for k, v in data.items() if v is not None}
    if d.pop("model", None) != MODEL["id"]:
        raise Problem("Expected model nb43", 404, "model_not_found")
    prompt = render(d.pop("messages", None))
    require(not ("max_tokens" in d and "max_completion_tokens" in d), "Use one token limit")
    limit = d.pop("max_completion_tokens", d.pop("max_tokens", None))
    require(limit is None or (type(limit) is int and 1 <= limit <= MAX_CONTEXT), "Expected 1 to 131072 tokens")
    stream = d.pop("stream", False)
    so = d.pop("stream_options", {})
    require(type(stream) is bool and isinstance(so, dict) and not set(so) - {"include_usage"}
            and (stream or not so) and type(so.get("include_usage", False)) is bool, "Invalid stream options")
    stop = d.pop("stop", [])
    if isinstance(stop, str):
        stop = [stop]
    require(isinstance(stop, list) and len(stop) <= 4 and
            all(isinstance(s, str) and 0 < len(s) <= 256 for s in stop), "Invalid stop sequences")
    temp, top_p = d.pop("temperature", TEMPERATURE), d.pop("top_p", TOP_P)
    top_k = d.pop("top_k", TOP_K)
    require(type(top_k) is int and 0 <= top_k <= 166144, "Invalid top_k")
    require(type(temp) in (int, float) and (temp == 0 or 0.0001 <= temp <= 2), "Invalid temperature")
    require(type(top_p) in (int, float) and 0.000001 <= top_p <= 1, "Invalid top_p")
    seed = d.pop("seed", secrets.randbelow(0xffffffff))
    require(type(seed) is int and 0 <= seed < 0xffffffff, "Invalid seed")
    require(d.pop("n", 1) == 1, "Only n=1 is supported")
    require(d.pop("presence_penalty", 0) == 0 and d.pop("frequency_penalty", 0) == 0,
            "Custom penalties are unavailable")
    require(d.pop("response_format", {"type": "text"}) == {"type": "text"}, "Text outputs only")
    require(d.pop("logprobs", False) is False and d.pop("store", False) is False, "Unsupported options")
    d.pop("user", None)
    if d:
        raise Problem("Unsupported request field: " + next(iter(d))[:64])
    return dict(prompt=prompt, limit=limit or 0, temperature=temp, top_p=top_p, top_k=top_k, seed=seed,
                stops=stop), stream, so.get("include_usage", False)


def split_stop(text, stops, final=False):
    first = min((text.index(s) for s in stops if s in text), default=-1)
    if first >= 0:
        return text[:first], "", True
    # Hold only the suffix which may still grow into a stop sequence.
    if not final:
        for n in range(min(len(text), max(map(len, stops), default=0) - 1), 0, -1):
            if any(s.startswith(text[-n:]) for s in stops):
                return text[:-n], text[-n:], False
    return text, "", False


def kv_mib(ctx, bits):
    # 22 layers x two loops, K and V, 1024 elements in each row.
    return (ctx * 88 * {4: 576, 8: 1088, 16: 2048}[bits] + b.MIB - 1) // b.MIB


def worker_command(home, ctx, bits=4, short=0):
    features = set(b.read("/proc/cpuinfo", 32768).split())
    b.require(platform.machine() in ("arm64", "aarch64")
              and {"asimddp", "i8mm", "asimdhp", "fphp"} <= features, "ARM64 FP16, dotprod and I8MM required")
    mask, dual = b.choose(24, False, os.sched_getaffinity(0), *(
        b.cpus(b.read("/sys/devices/system/node/node%d/cpulist" % i)) for i in (0, 1)))
    state = b.snapshot()
    kv = kv_mib(ctx, bits) + kv_mib(short, 16)
    need = b.RESERVE + kv
    b.require(not state["unresolved"] and (state["avail_mib"] or 0) >= need,
              f"Need {need} MiB available for ctx={ctx} KV={bits}. Check RAM/cgroup or lower NB43_CONTEXT")
    env = dict(LC_ALL="C", NB_RESIDENT="1", NB_K=str(bits), NB_V=str(bits), NB_SLACK="0",
               NB_RP="1.05", NB_DRP="1.05", NB_TRIM="1", NB_DROP="1", NB_LAZY="1",
               NB_FLAT="1", NB_N2_B1="neon", NB_PRINT="1", NB_PLAIN="1", NB_TUNE="1",
               NB_T32=str(home / b.T32), NB_FAST3="1", NB_TEAM="1", NB_MTP=str(home / b.MTP4),
               NB_CONTINUOUS="1", NB_LIVE="1", NB_RUN18="1", NB_RUN19="1", NB_RUN20="1",
               NB_JOINT="1", NB_NATIVE_PAIR="1", NB_LANE="fixed", **b.placement_env(dual, False))
    if short:
        env["NB_SHORT_CTX"] = str(short)
    cmd = [str(home / b.BIN), "-m", str(home / b.MAIN), "-c", str(ctx), "-b", "128",
           "-ub", "128", "-ngl", "0", "-t", "24", "-tb", "24", "-fa", "on", "--temp", "0",
           "--repeat-penalty", "1", "--fit", "off", "-n", str(ctx), "--offline"]
    parent = os.getpid()
    return dict(args=cmd, env=env, preexec_fn=lambda: b.setup_child(mask, parent, None, as_mib=9216 + kv))


class Worker:
    def __init__(self, command, ctx, timeout):
        self.timeout = timeout
        self.ctx = ctx
        self.short = int(command.get("env", {}).get("NB_SHORT_CTX", 0))
        self.bits = int(command.get("env", {}).get("NB_K", 4))
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(**command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            if self.line() != ["READY", str(ctx)]:
                raise RuntimeError("Worker startup failed")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def line(self):
        line = self.proc.stdout.readline(128)
        if not line.endswith(b"\n"):
            raise RuntimeError("Worker closed its pipe")
        self.last_progress = time.monotonic()
        return line.decode("ascii").split()

    def write(self, buf):
        self.proc.stdin.write(buf)
        self.proc.stdin.flush()

    def watchdog(self, finished):
        # Long prompts and completions can take hours. Limit silence only.
        left = self.timeout
        while not finished.wait(left):
            left = self.timeout - (time.monotonic() - self.last_progress)
            if left <= 0:
                self.proc.kill()
                return

    def generate(self, params, send, warmup=False, metrics=None):
        if not self.lock.acquire(False):
            raise Problem("Model busy, retry later", 429, "rate_limit_error")
        finished = threading.Event()
        self.last_progress = time.monotonic()
        timer = threading.Thread(target=self.watchdog, args=(finished,), daemon=True)
        try:
            timer.start()
            return self._generate(send=send, warmup=warmup, metrics=metrics, **params)
        except Problem:
            raise
        except Exception as error:
            # Never reuse a desynchronized stream. The main thread notices an
            # exited worker even while idle and systemd restarts the unit.
            self.proc.kill()
            raise Problem("Inference worker unavailable", 503, "server_error") from error
        finally:
            finished.set()
            timer.join()
            self.lock.release()

    def _generate(self, prompt, limit, temperature, top_p, top_k, seed, stops, send, warmup, metrics):
        start = time.monotonic()
        self.write(f"RUN {len(prompt)} {limit} {temperature} {top_p} {seed} {top_k}\n".encode() + prompt)
        status, count = self.line()
        if status == "CONTEXT":
            raise Problem(f"Input ({count} tokens) and requested output exceed {self.ctx} tokens", code="context_length_exceeded")
        if status != "BEGIN":
            raise RuntimeError("Bad worker header")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = ""
        tokens = 0
        connected = send(None)
        heartbeat = time.monotonic()
        processed = 0
        first = None
        stopped = False
        while True:
            parts = self.line()
            if len(parts) == 2 and parts[0] == "PROMPT":
                processed = int(parts[1])
                if connected and time.monotonic() - heartbeat >= 10:
                    connected = send("")
                    heartbeat = time.monotonic()
                self.write(b"+" if connected else b"-")
                continue
            if len(parts) == 6 and parts[0] == "END" and parts[1] in ("length", "stop"):
                break
            if len(parts) != 3 or parts[0] != "TOK" or not 0 <= int(parts[2]) <= 65536:
                raise RuntimeError("Bad token frame")
            size = int(parts[2])
            piece = self.proc.stdout.read(size)
            if len(piece) != size:
                raise RuntimeError("Incomplete token frame")
            if not tokens:
                first = time.monotonic()
            tokens += 1
            text, pending, stopped = split_stop(pending + decoder.decode(piece), stops)
            if text and connected:
                connected = send(text)
            self.write(b"-" if stopped or not connected else b"+")
        if not stopped and connected:
            text, _, stopped = split_stop(pending + decoder.decode(b"", final=True), stops, final=True)
            if text:
                send(text)
        elapsed = time.monotonic() - start
        pre, dec, pipe, sample = map(int, parts[2:])
        if dec:
            processed = int(count) - 1
        reason = "stop" if stopped else parts[1]
        ttft = ((first or start) - start) * 1000
        if not warmup:
            print("CHAT prompt=%s output=%d elapsed_ms=%.1f first_token_ms=%.1f" %
                  (count, tokens, elapsed * 1000, ttft), flush=True)
        if metrics is not None:
            metrics["decode_tps"] = tokens * 1e6 / max(dec, 1)
        kind = "WARMUP" if warmup else "SPEED"
        finish = "warmup" if warmup else (reason if connected else "disconnected")
        print(f"{kind} decode_tps={tokens * 1e6 / max(dec, 1):.2f} total_tps={tokens / max(elapsed, 1e-6):.2f} "
              f"prefill_tps={processed * 1e6 / max(pre, 1):.2f} prefilled={processed} prompt={count} output={tokens} "
              f"limit={limit or self.ctx-int(count)} ttft_ms={ttft:.1f} prefill_ms={pre/1000:.1f} "
              f"decode_ms={dec/1000:.1f} pipe_ms={pipe/1000:.1f} sample_ms={sample/1000:.1f} "
              f"temperature={temperature} top_p={top_p} top_k={top_k} "
              f"finish={finish}", flush=True)
        return reason, dict(prompt_tokens=int(count), completion_tokens=tokens, total_tokens=int(count)+tokens)


def encoded(data):
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    server_version = "nb43"
    sys_version = ""
    # Close each connection after one response, including all error paths.
    protocol_version = "HTTP/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(15)
        self.streaming = False

    def log_message(self, *args):
        pass  # Never log URLs, request content, generated text or credentials.

    def respond(self, body, status=200, metrics=None):
        raw = encoded(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if metrics:
            self.send_header("X-NB43-Decode-TPS", "%.3f" % metrics["decode_tps"])
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if status == 429:
            self.send_header("Retry-After", "2")
        self.end_headers()
        self.wfile.write(raw)

    def event(self, data):
        self.wfile.write(b"data: " + encoded(data) + b"\n\n")

    def chat(self):
        require(not self.headers.get_all("Transfer-Encoding"), "Use Content-Length")
        require(self.headers.get_content_type() == "application/json", "Expected application/json")
        lengths = self.headers.get_all("Content-Length", [])
        require(len(lengths) == 1 and lengths[0].isdigit() and len(lengths[0]) <= 8,
                "Invalid Content-Length")
        length = int(lengths[0])
        if length > MAX_BODY:
            raise Problem("Body too large", 413)
        raw = self.rfile.read(length)
        require(len(raw) == length, "Truncated body")
        try:
            params, stream, include = options(json.loads(raw.decode("utf-8")))
        except (ValueError, RecursionError):
            raise Problem("Invalid UTF-8 JSON") from None

        base = dict(id="chatcmpl-" + secrets.token_hex(12), created=int(time.time()),
                    object="chat.completion.chunk" if stream else "chat.completion", model=MODEL["id"])
        content = []
        if include:
            base["usage"] = None

        def chunk(delta, reason=None):
            self.event(dict(base, choices=[dict(index=0, delta=delta, logprobs=None, finish_reason=reason)]))

        def send(text):
            if not stream:
                if text is not None:
                    content.append(text)
                return True
            try:
                if text is None:
                    self.streaming = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    chunk({"role": "assistant", "content": ""})
                elif text == "":
                    self.wfile.write(b": prefill\n\n")
                else:
                    chunk({"content": text})
                return True
            except OSError:
                return False

        metrics = {}
        reason, usage = self.server.worker.generate(params, send, metrics=metrics)
        if stream:
            chunk({}, reason)
            if include:
                self.event(dict(base, choices=[], usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = dict(role="assistant", content="".join(content))
            self.respond(dict(base, usage=usage, choices=[dict(index=0, message=message,
                                                              logprobs=None, finish_reason=reason)]), metrics=metrics)

    def route(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        worker = self.server.worker
        if self.command == "GET" and path == "/health":
            ready = worker.proc.poll() is None
            return self.respond(dict(status="ok" if ready else "error", busy=worker.lock.locked(),
                                     version=b.VERSION, context=worker.ctx, kv_bits=worker.bits,
                                     short_fp16=worker.short, max_output=worker.ctx, temperature=TEMPERATURE, top_p=TOP_P,
                                     top_k=TOP_K, mtp="v4"), 200 if ready else 503)
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), self.server.bearer):
            raise Problem("Invalid API key", 401, "authentication_error")
        if self.command == "GET":
            if path == "/v1/models":
                return self.respond(dict(object="list", data=[MODEL]))
            if path == "/v1/models/" + MODEL["id"]:
                return self.respond(MODEL)
        if self.command == "POST" and path == "/v1/chat/completions":
            return self.chat()
        raise Problem("Unknown endpoint", 404)

    def handle_api(self):
        try:
            try:
                self.route()
            except Problem as error:
                if self.streaming:
                    self.event(error.body())
                else:
                    self.respond(error.body(), error.status)
        except OSError:
            pass  # Client closed or timed out.

    do_GET = do_POST = handle_api


class Server(ThreadingHTTPServer):
    def __init__(self, bind, worker, key):
        self.worker = worker
        self.bearer = b"Bearer " + key
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(bind, Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def service_actions(self):
        if self.worker.proc.poll() is not None:
            raise RuntimeError("Worker exited, restarting service")


def notify():
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            if address.startswith("@"):
                address = "\0" + address[1:]
            s.sendto(b"READY=1\nSTATUS=NB43 model loaded", address)


def serve():
    key = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "api-key").read_bytes().strip()
    b.require(32 <= len(key) <= 256 and all(32 < c < 127 for c in key), "Invalid API credential")
    host = str(ipaddress.IPv4Address(os.environ.get("NB43_HOST", "127.0.0.1")))
    port = int(os.environ.get("NB43_PORT", "8000"))
    ctx = int(os.environ.get("NB43_CONTEXT", str(MAX_CONTEXT)))
    bits = int(os.environ.get("NB43_KV_BITS", "4"))
    short = int(os.environ.get("NB43_SHORT_CONTEXT", "4096"))
    if bits == 16 or short >= ctx:
        # A smaller deployment should still exercise its configured KV type.
        short = 0
    timeout = int(os.environ.get("NB43_TIMEOUT", "300"))
    b.require(1024 <= ctx <= MAX_CONTEXT and ctx % 1024 == 0 and bits in (4, 8, 16)
              and 0 <= short <= 8192 and short % 1024 == 0
              and 1024 <= port <= 65535 and 30 <= timeout <= 3600,
              "Check service.conf")
    short = min(short, ctx)
    home = Path("/opt/nb43")
    with (home / b.BIN).open("rb") as f:
        spec = b.FILES[b.BIN]
        b.require(os.fstat(f.fileno()).st_size == spec["bytes"] and b.sha(f, spec["bytes"]) == spec["sha256"],
                  "Binary hash mismatch")
    command = worker_command(home, ctx, bits, short)
    worker = Worker(command, ctx, timeout)
    try:
        with Server((host, port), worker, key) as server:
            # Exercise actual prefill and a paired graph before signalling readiness.
            warm, _, _ = options(dict(model=MODEL["id"], messages=[dict(role="user", content="你好")],
                                      max_tokens=2))
            worker.generate(warm, lambda _: True, warmup=True)
            if short:
                worker.generate(dict(warm, limit=0), lambda _: False, warmup=True)
            print(f"Ready {b.VERSION} {host}:{port} ctx={ctx} kv_bits={bits} kv_mib={kv_mib(ctx, bits)} short_fp16={short} "
                  f"engine={b.BIN} sha256={b.FILES[b.BIN]['sha256']} T32 MTP=v4 12+12", flush=True)
            notify()
            server.serve_forever()
    finally:
        worker.close()
