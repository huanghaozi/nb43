#!/usr/bin/env python3
"""Nanbeige4.3 CPU runner. With no arguments, inspect only. Linux arm64."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

VERSION = "v0.1.22"
T32_RELEASE = "v0.1.6"
URL = "https://github.com/huanghaozi/nb43/releases/download/"
HF = "https://huggingface.co/huanghaozi/Nanbeige4.3-3B-G256-DFlash2-GGUF/resolve/96d701fe2c7ad9d3f8bbf632d66c504e8f57623a/"
BIN = "nb43-" + VERSION
MANIFEST = {
  "files": {
    "main-G256.gguf": {
      "bytes": 2349956320,
      "sha256": "b8a1e189f3d3e4e6f0c8658f8a62663d3d12733b2bbdf1915283c17131be5b21",
      "parts": [
        "main-G256.gguf.00",
        "main-G256.gguf.01",
        "main-G256.gguf.02",
        "main-G256.gguf.03",
        "main-G256.gguf.04",
        "main-G256.gguf.05",
        "main-G256.gguf.06",
        "main-G256.gguf.07",
        "main-G256.gguf.08",
        "main-G256.gguf.09",
        "main-G256.gguf.10",
        "main-G256.gguf.11",
        "main-G256.gguf.12",
        "main-G256.gguf.13",
        "main-G256.gguf.14",
        "main-G256.gguf.15",
        "main-G256.gguf.16",
        "main-G256.gguf.17"
      ]
    },
    "draft-G256.gguf": {
      "bytes": 495264992,
      "sha256": "2b7a968ad01d09d5300419dbfc06b7fc8a3b91f8a7b665a846890ec3b17cb08d",
      "parts": [
        "draft-G256.gguf.00",
        "draft-G256.gguf.01",
        "draft-G256.gguf.02",
        "draft-G256.gguf.03"
      ]
    },
    "coarse-384.bin": {
      "bytes": 69182464,
      "sha256": "492625e89ab83a33c8578b405bf39e75bebc5a39ca1d5c8b6970dcd601d8d42a",
      "parts": [
        "coarse-384.bin"
      ]
    }
  },
  "parts": {
    "main-G256.gguf.00": [
      134217728,
      "481e11bf68901c8dbe9ef9b178740b8ea59171e715d77c7f19a34537ed0f9d28"
    ],
    "main-G256.gguf.01": [
      134217728,
      "b5247d3e00a0a63ce733fff227b410d5b8f77b6fb0b8a4b68aa6a0612c0f9843"
    ],
    "main-G256.gguf.02": [
      134217728,
      "a35fb082913c381b1c0f031d91bc5c8f32c8b9ed1f09703b6a80aa77448de02c"
    ],
    "main-G256.gguf.03": [
      134217728,
      "eefb69ff9900fee136309a63bfc6a373b35a1c988ddbf27d9acb5be22102350b"
    ],
    "main-G256.gguf.04": [
      134217728,
      "ea2f65b6e7046b4a6d2a746d91d3a35dba29fc539b4ee909ae9d4ce69905ed82"
    ],
    "main-G256.gguf.05": [
      134217728,
      "4a8e35144c0faacec7172ebb7bd51625fb6d02d26fb92a3c939dc6fdd40bfbfd"
    ],
    "main-G256.gguf.06": [
      134217728,
      "ef1dd89805a3f8df1d28cfe620d3382ce7f7526929263fd4999f2170fd3f8e9e"
    ],
    "main-G256.gguf.07": [
      134217728,
      "c4b49ab898481f29d5cce9124107b590e18d249f94b67930c0be07a7cb32b5e0"
    ],
    "main-G256.gguf.08": [
      134217728,
      "6f38d46b478b9e6d21fac2a6782cb98f5fb7121a2057b16de1e62c15069f7013"
    ],
    "main-G256.gguf.09": [
      134217728,
      "85eb8e7b7d989f070c7be0abed60ded88f56d042b2fbdddf8be6827240e095f9"
    ],
    "main-G256.gguf.10": [
      134217728,
      "73c034217037525746782b2e9f1dbabcc6c167898a06fc158a146294947ed7c3"
    ],
    "main-G256.gguf.11": [
      134217728,
      "40560c0e99e553354f325ae942963ec107fa4786dafa75f22d93225675258c1e"
    ],
    "main-G256.gguf.12": [
      134217728,
      "3254f4903a6eb4611ff78eabdd4b7108db9d2f69fe7c23c8911248f1a6b82805"
    ],
    "main-G256.gguf.13": [
      134217728,
      "4821c970c2109bf7548c027da117d0d331a1e2e2d32c8aab3b7e2374f506b231"
    ],
    "main-G256.gguf.14": [
      134217728,
      "473266daed69a15f38f5ccace4b655551dbc6be18dcb494f75252c257246c7ca"
    ],
    "main-G256.gguf.15": [
      134217728,
      "b80c5901fbf23dd2a5f6ed7fdd04d5fe01d34b3f9f967f6e1be640bde3677ccb"
    ],
    "main-G256.gguf.16": [
      134217728,
      "3bfa4b00d70b9e8ca42417b38b8acad0fce2cbd6db036cc9db929d1b23a20e19"
    ],
    "main-G256.gguf.17": [
      68254944,
      "ebddc97a17445608d492259f5368fe526ac8b34700833680fd74a835038cb5f1"
    ],
    "draft-G256.gguf.00": [
      134217728,
      "17ba3772c95c0686b31690fb3ed397c5030fabad4b51e026372b47c32cd4bfb6"
    ],
    "draft-G256.gguf.01": [
      134217728,
      "25181f2e6d6cfca6e6c2ce8d4c0686c0b491e081463a280f79d07a0ce5bb3f38"
    ],
    "draft-G256.gguf.02": [
      134217728,
      "c4de78c3b78c8a7e660d2bd1f39587741e92d6ab8f9942125c9433b195f79d1b"
    ],
    "draft-G256.gguf.03": [
      92611808,
      "d211b0b30198afb034017a30422d92fef5501fbf4e381b16bdc3bf3379e2dbc2"
    ],
    "coarse-384.bin": [
      69182464,
      "492625e89ab83a33c8578b405bf39e75bebc5a39ca1d5c8b6970dcd601d8d42a"
    ]
  }
}
T32 = "t32-v1.bin"
EXTRA = {
  "files": {
    "t32-v1.bin": {
      "bytes": 1377644640,
      "parts": [
        "t32-v1.bin.00",
        "t32-v1.bin.01",
        "t32-v1.bin.02",
        "t32-v1.bin.03",
        "t32-v1.bin.04",
        "t32-v1.bin.05",
        "t32-v1.bin.06",
        "t32-v1.bin.07",
        "t32-v1.bin.08",
        "t32-v1.bin.09",
        "t32-v1.bin.10"
      ],
      "sha256": "e1fb2075a5235d8a15d0342b17178cbb359f39039be1597f6995c0c257f72ee7"
    }
  },
  "parts": {
    "t32-v1.bin.00": [
      134217728,
      "9c5e21edf4c02bc05886ec0ad18351a797331881c0c4ae21e29c407e4ca7c86b"
    ],
    "t32-v1.bin.01": [
      134217728,
      "652aab58d149a5b86bee38c7bc20d3b9be54f487361ef82a1c30a959db687f73"
    ],
    "t32-v1.bin.02": [
      134217728,
      "5b17fa95e4b2be390035585acf8d5aa4427802072747b3e8e2f36a704b7697e6"
    ],
    "t32-v1.bin.03": [
      134217728,
      "14c69eef01d7b6e9b089a0699cba6ac8f1df8a75e445a62f8a6618140fa27d16"
    ],
    "t32-v1.bin.04": [
      134217728,
      "75e2d170f422c3d85b9992b632fbe2655a9e3f4753ed7673f5bb4eac29d1636c"
    ],
    "t32-v1.bin.05": [
      134217728,
      "5e80ce7d65f0b33442ade48add510558bf68c5d71d70399ac66d0f5d6a205bcc"
    ],
    "t32-v1.bin.06": [
      134217728,
      "a532f18808c2b5ce6c0a4788e028acf0d9f0d808ac0cdf99bd7697da87e5a337"
    ],
    "t32-v1.bin.07": [
      134217728,
      "2c5100bfcf8ff773e24bdf9bf4595b14d8200fe5020f95d4315f47c11c3b91ed"
    ],
    "t32-v1.bin.08": [
      134217728,
      "a03ec4db99ae3754d3ccec42b7611e2dce0d139d5eb5dd0589cda103ff9a825c"
    ],
    "t32-v1.bin.09": [
      134217728,
      "80f9de6de7102e0d6f6b695b957724de99805ed32526e199fd7585cd43426bad"
    ],
    "t32-v1.bin.10": [
      35467360,
      "4b4d34c9edcc0bd73bbc51676648e5729834020d0c9f689490bbd6c9e542a5c6"
    ]
  }
}
FILES, PARTS = MANIFEST["files"], MANIFEST["parts"]
FILES.update(EXTRA["files"])
PARTS.update(EXTRA["parts"])
MTP = "mtp-v1.bin"
FILES[MTP] = dict(bytes=4351130, sha256="8c46a43dba80a133755b3a2691a770b54b94145f22800ed52514dc97da7362c7", parts=[MTP])
PARTS[MTP] = [FILES[MTP]["bytes"], FILES[MTP]["sha256"]]
MTP2 = "mtp-v2.bin"
FILES[MTP2] = dict(bytes=8677658, sha256="de75000c26f44edc1a753af0f7112a55ba8ffffe9811a1c595765227555bf836", parts=[MTP2])
PARTS[MTP2] = [FILES[MTP2]["bytes"], FILES[MTP2]["sha256"]]
MTP3 = "mtp-v3.bin"
FILES[MTP3] = dict(bytes=8973338, sha256="ef8f464bf8263866914a14a93ddbf83ae3356911a658c4b5d5c7a884577b81f4", parts=[MTP3])
PARTS[MTP3] = [FILES[MTP3]["bytes"], FILES[MTP3]["sha256"]]
MTP4 = "mtp-v4.bin"
FILES[MTP4] = dict(bytes=8973338, sha256="6025b0912ea1c6108b483411f1406dde96bdaf47da8c2c8250c3c308750002a8", parts=[MTP4])
PARTS[MTP4] = [FILES[MTP4]["bytes"], FILES[MTP4]["sha256"]]
FILES[BIN] = dict(bytes=9071504, sha256="87d0ecaba59290b31eb528d7e7735b85104ab6784dfe0b4eb52cf2e42d4a5da2", parts=["nb43"])
PARTS["nb43"] = [FILES[BIN]["bytes"], FILES[BIN]["sha256"]]
MAIN, DRAFT, COARSE = "main-G256.gguf", "draft-G256.gguf", "coarse-384.bin"
HOME = Path(__file__).resolve().parent / (".nb43-" + str(os.getuid()))
MIB = 1024 * 1024
RESERVE = 4096


def read(path, cap=16384):
    try:
        with open(path, "rb") as f:
            return f.read(cap).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def number(s):
    return int(s) if s.isdecimal() else None


def levels():
    """Visible cgroup v1 and v2 ancestors including nested systemd scopes."""
    memberships = {}
    for entry in read("/proc/self/cgroup").splitlines():
        fields = entry.split(":", 2)
        if len(fields) != 3:
            continue
        for typ in fields[1].split(","):
            if typ in ("", "memory", "cpu"):
                memberships[typ] = fields[2]
    result = []
    for line in read("/proc/self/mountinfo", 262144).splitlines():
        parts = line.split(" - ")
        if len(parts) != 2:
            continue
        head, tail = parts[0].split(), parts[1].split()
        if len(head) < 5 or len(tail) < 3 or tail[0] not in ("cgroup2", "cgroup"):
            continue
        root, base = [Path(k.replace(r"\040", " ")) for k in head[3:5]]
        controllers = [""] if tail[0] == "cgroup2" else tail[2].split(",")
        for typ in controllers:
            if typ not in memberships:
                continue
            here = Path(memberships[typ])
            try:
                rel = here.relative_to(root)
            except ValueError:
                rel = here.relative_to("/")
            if ".." in rel.parts:
                continue
            p = base / rel
            while True:
                if (typ, p) not in result:
                    result.append((typ, p))
                if p == base:
                    break
                p = p.parent
    return result


def counters(text):
    out = {}
    for line in text.splitlines():
        a = line.split()
        if len(a) >= 2 and a[1].isdigit():
            out[a[0].rstrip(":")] = int(a[1])
    return out


def psi(s):
    m = re.search(r"^some avg10=([0-9.]+)", s, re.M)
    return float(m[1]) if m else None


def snapshot(paths=None):
    paths = levels() if paths is None else paths
    ma = counters(read("/proc/meminfo")).get("MemAvailable")
    free = [] if ma is None else [ma // 1024]
    pressure = {"memory": [], "cpu": []}
    quotas = []
    events = {}
    throttle = None
    unknown = not paths
    timeline = []
    for name in pressure:
        pressure[name].append(psi(read("/proc/pressure/" + name)))
    for typ, p in paths:
        if not p.is_dir():
            unknown = True
            continue
        ev = {}
        t = None
        if typ == "":
            for name in pressure:
                pressure[name].append(psi(read(p / (name + ".pressure"))))
            limits = [read(p / f) for f in ("memory.max", "memory.high")]
            used = number(read(p / "memory.current"))
            q = read(p / "cpu.max").split()
            ev = counters(read(p / "memory.events"))
            for key in ["oom", "oom_kill", "high", "max"]:
                if key in ev:
                    events[key] = max(events.get(key, 0), ev[key])
        elif typ == "memory":
            limits = [read(p / "memory.limit_in_bytes")]
            used = number(read(p / "memory.usage_in_bytes"))
            q = []
            fail = number(read(p / "memory.failcnt"))
            if fail is not None:
                ev["max"] = fail
                events["max"] = max(events.get("max", 0), fail)
        else:
            limits = []
            used = None
            q = [read(p / "cpu.cfs_quota_us"), read(p / "cpu.cfs_period_us")]
        if typ != "memory":
            t = counters(read(p / "cpu.stat")).get("nr_throttled")
            if t is not None and throttle is None:
                throttle = t
        timeline.append(
            {**{k: ev.get(k, 0) for k in ("oom", "oom_kill", "high", "max")}, "nr_throttled": t or 0}
        )
        for limit in limits:
            cap = number(limit)
            if cap is not None:
                if used is None:
                    unknown = True
                else:
                    free.append(max(0, cap - used) // MIB)
        if len(q) == 2 and q[0].isdigit() and q[1].isdigit() and int(q[1]) > 0:
            quotas.append(int(q[0]) / int(q[1]))

    def peak(v):
        return max((x for x in pressure[v] if x is not None), default=None)

    up = read("/proc/uptime").split()
    load = read("/proc/loadavg").split()
    return dict(
        avail_mib=min(free) if free else None,
        host_mib=ma // 1024 if ma is not None else None,
        cpu_quota=min(quotas) if quotas else None,
        oom=counters(read("/proc/vmstat", 65536)).get("oom_kill"),
        memory_psi=peak("memory"),
        cpu_psi=peak("cpu"),
        events=events,
        levels=len(paths),
        timeline=timeline,
        unresolved=unknown,
        nr_throttled=throttle,
        cpus=len(os.sched_getaffinity(0)),
        load1=float(load[0]) if load else None,
        uptime_s=int(float(up[0])) if up else None,
    )


def stop_reason(s, prior=None):
    if s["unresolved"]:
        return "cgroup path or usage unavailable"
    if s["host_mib"] is None or s["avail_mib"] is None:
        return "memory headroom unknown"
    if s["avail_mib"] < RESERVE:
        return "headroom below %d MiB" % RESERVE
    if s["cpu_quota"] is not None and s["cpu_quota"] < 1:
        return "CPU quota below 1 core"
    if (s["memory_psi"] or 0) >= 1:
        return "memory pressure (avg10 at least 1%)"
    if (s["cpu_psi"] or 0) >= 20:
        return "CPU pressure (avg10 at least 20%)"
    if s["load1"] is not None and s["load1"] >= max(1, 0.7 * s["cpus"]):
        return "high system load"
    if prior:
        for k in ["oom", "oom_kill", "high", "max"]:
            if s["events"].get(k, 0) > prior["events"].get(k, 0):
                return "memory.events increased: " + k
        if (s["oom"] or 0) > (prior["oom"] or 0):
            return "host OOM count increased"
        if (s["nr_throttled"] or 0) > (prior["nr_throttled"] or 0):
            return "CPU quota throttling increased"
        for old, new in zip(prior.get("timeline", []), s.get("timeline", [])):
            for k, v in new.items():
                if v > old.get(k, 0):
                    return "cgroup counter increased: " + k
    return ""



def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def private_dir(path):
    path.mkdir(mode=0o700, exist_ok=True)
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077,
            "need a private directory owned by this user: " + str(path))


def check_file(path):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_nlink == 1,
            "unsafe cache file: " + path.name)
    return st


def sha(f, size):
    h = hashlib.sha256()
    while size:
        block = f.read(min(MIB, size))
        if not block:
            return ""
        h.update(block)
        size -= len(block)
    return h.hexdigest()


def stamp(st, spec):
    return f"{st.st_ino} {st.st_mtime_ns} {st.st_ctime_ns} {spec['sha256']}"


def valid(path, spec, force=False):
    st = check_file(path)
    if st is None or st.st_size != spec["bytes"]:
        return False
    tag = path.with_name(path.name + ".ok")
    if check_file(tag) and not force and read(tag, 256) == stamp(st, spec):
        return True
    with path.open("rb") as f:
        if sha(f, st.st_size) != spec["sha256"]:
            return False
    tag.write_text(stamp(st, spec))
    return True


def fetch(f, offset, url, size, digest):
    # Inherit the user's wget proxy config. Cap retries, bandwidth and data size.
    for attempt in range(2):
        f.seek(offset)
        f.truncate()
        f.flush()
        require(shutil.disk_usage(HOME).free >= size + 512*MIB, "free disk space too low")
        def limit():
            _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            resource.setrlimit(resource.RLIMIT_FSIZE, (offset + size, hard))
        proc = subprocess.run(["wget", "--https-only", "-q", "-T", "35", "-t", "1",
                               "--limit-rate=10m", "-O", "-", url],
                              stdin=subprocess.DEVNULL, stdout=f, preexec_fn=limit)
        f.seek(offset)
        if not proc.returncode and sha(f, size) == digest:
            return
        print("retry" if attempt == 0 else "failed", url.rsplit("/", 1)[-1], "wget", proc.returncode, flush=True)
    raise RuntimeError("download or SHA256 failed; rerun the same command to resume")


def install(key, hf=False, force=False):
    spec = FILES[key]
    release = {BIN: VERSION, MTP4: "v0.1.19", MTP3: "v0.1.15", MTP2: "v0.1.14", MTP: "v0.1.13", T32: T32_RELEASE}.get(key, "weights-v1")
    path = HOME / key
    if not valid(path, spec, force or key in (BIN, MTP, MTP2, MTP3, MTP4)):
        stage = HOME / (key + ".part")
        existing = check_file(stage)
        require(shutil.which("wget"), "wget missing")
        total = spec["bytes"]
        need = max(0, total - (existing.st_size if existing else 0))
        require(shutil.disk_usage(HOME).free >= need + 512*MIB, "free disk space too low")
        with stage.open("r+b" if existing else "x+b", buffering=0) as f:
            if hf and key not in (BIN, MTP, MTP2, MTP3, MTP4, T32):
                print("HF", key, total, flush=True)
                fetch(f, 0, HF + key, total, spec["sha256"])
            else:
                offset = 0
                for i, name in enumerate(spec["parts"]):
                    size, digest = PARTS[name]
                    f.seek(offset)
                    if sha(f, size) != digest:
                        print("GH", key, i+1, "/", len(spec["parts"]), flush=True)
                        fetch(f, offset, URL + release + "/" + name,
                              size, digest)
                    offset += size
            f.truncate(total)
            f.seek(0)
            require(sha(f, total) == spec["sha256"], "invalid file " + key)
        if key == BIN:
            stage.chmod(0o700)
        stage.replace(path)
        tag = HOME / (key + ".ok")
        check_file(tag)
        tag.write_text(stamp(path.stat(), spec))
    print("OK", key, flush=True)


def cpus(s):
    out = set()
    for item in s.split(","):
        lo, _, hi = item.partition("-")
        if lo:
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def choose(n, single, allowed, a, b):
    # Keep the lowest allowed CPU free for other work, including SSH.
    usable = allowed - {min(allowed)}
    if single or n == 2:
        pool = sorted(a & usable)
        require(len(pool) >= n, "not enough node 0 CPUs after reserving one")
        return pool[:n], False
    aa, bb = sorted(a & usable)[:n//2], sorted(b & usable)[:n//2]
    require(len(aa) == len(bb) == n//2 and max(aa) < min(bb),
            "need ordered node 0 and 1 CPUs for this split")
    return aa + bb, True


def render(text):
    require(text.strip() and "<|im_" not in text and "\0" not in text, "empty or invalid user input")
    return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def setup_child(cpulist, parent, timeout, as_mib=9216):
    libc = ctypes.CDLL(None, use_errno=True)
    # Ask the kernel to stop this job if the launcher dies, even on SSH loss.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        os._exit(125)
    limits = [(resource.RLIMIT_CORE, 0), (resource.RLIMIT_AS, as_mib*MIB)]
    if timeout is not None:  # The service uses an inactivity watchdog instead.
        limits.append((resource.RLIMIT_CPU, timeout*len(cpulist)))
    for what, cap in limits:
        prev, hard = resource.getrlimit(what)
        resource.setrlimit(what, (cap if prev < 0 else min(cap, prev), hard))
    os.sched_setaffinity(0, cpulist)


def metric_line(line):
    # Only DFlash contains a private prompt path. Keep attn_path intact.
    if line.startswith("DFLASH path="):
        _, sep, tail = line.rpartition(" n=")
        return "DFLASH n=" + tail if sep else "DFLASH incomplete"
    return line


def host_numa():
    return counters(read("/proc/vmstat", 65536))


def host_delta(start, end):
    def delta(k):
        return end[k]-start[k] if k in start and k in end and end[k] >= start[k] else "?"
    return "HOST whole_process_window hints=%s local_hints=%s migrated=%s" % (
        delta("numa_hint_faults"), delta("numa_hint_faults_local"), delta("numa_pages_migrated"))


def monitor(command, env, mask, timeout, paths, before, compact=False):
    vm = host_numa() if env.get("NB_RUN18") else None
    start = time.monotonic()
    parent = os.getpid()
    with tempfile.TemporaryFile(dir=HOME) as logs:
        p = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=logs, cwd=HOME,
                             preexec_fn=lambda: setup_child(mask, parent, timeout))
        try:
            while True:
                try:
                    out = p.communicate(timeout=0.5)[0]
                    break
                except subprocess.TimeoutExpired:
                    require(time.monotonic() - start < timeout, "wall timeout")
                    usage = counters(read("/proc/%d/status" % p.pid))
                    require(usage.get("VmRSS", 0) < 6144*1024, "RSS >= 6 GiB")
                    require(usage.get("VmSwap", 0) < 32*1024, "swapping")
                    why = stop_reason(snapshot(paths), before)
                    require(not why, why)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdout.close()
        logs.seek(0)
        lines = logs.read(512*1024).decode("utf-8", "replace").splitlines()
    wall = time.monotonic()-start
    if p.returncode:
        for x in lines[-5:]:
            print(x[:190])
        raise RuntimeError("engine exit %d (check prompt length, CPU and memory)" % p.returncode)
    answer = out.decode("utf-8","replace").strip()
    if not compact:
        print("".join(c for c in answer if c.isprintable() or c in "\n\t"))
    keep = ("PLAN ", "RAM decoded ", "NUMA ", "COARSE ", "FLAT ", "PLAIN ", "DFLASH ",
            "COMPACT8 ", "DENSE8 ", "PAGES ", "LOCAL ", "WORK ", "WINDOW ", "DIGEST ", "LANE ", "PAIR ",
            "ROUTE ", "REGION ", "FOLD ", "POLICY ", "STALL ", "SPAN ", "SUFFIX ", "LIVE ", "PHASE ", "END2END ", "HEAD2 ", "SCHED ", "TAIL ", "TARGET ", "ROUNDS ", "NATIVE ", "CAUSE ", "SLOW ", "MTP ", "VERIFY ", "PAIRED ", "OUTCOME ", "BUDGET ", "CAPTURE ", "PROPOSE ", "SHARE ", "MODEL ", "TEAM ", "BLOCK ", "SYNC ", "SPLIT ", "FLOW ", "MATCH ", "RATE ", "FUSE ", "WEIGHT ", "REUSE ", "HOT ", "STREAM ", "TIME ", "TEST ", "OPS ", "COST ", "REST ", "WAIT ", "READ ")
    metrics = [metric_line(x) for x in lines if x.startswith(keep)]
    if vm is not None:
        metrics.append(host_delta(vm, host_numa()))
    if not compact:
        print("\n".join(metrics))
    require(any(x.startswith(("PLAIN ", "DFLASH ")) for x in metrics), "missing decode report")
    print("DONE wall=%.2fs  tps=decode only  VmHWM=KiB" % wall, flush=True)
    return metrics

def guard(paths, n):
    s = snapshot(paths)
    why = stop_reason(s)
    require(not why, why)
    require(s["avail_mib"] >= 10240, "need 10 GiB of available headroom before inference")
    require(s["cpu_quota"] is None or s["cpu_quota"] >= n, "CPU quota below requested threads")
    require((s["load1"] or 0) <= max(2, s["cpus"]/3), "machine busy")
    return s


PLAIN_MODES = {"p": (4, False), "a": (4, True), "p8": (8, False),
               "a8": (8, True), "p16": (16, False), "k": (16, False), "m": (16, False), "j": (16, False),
               "t": (16, False), "n": (16, False), "x": (16, False),
               "z16": (16, False), "24": (24, False), "ab": (24, False), "r": (24, False),
               "m1": (24, False), "m2": (24, False), "u": (24, False), "w": (24, False), "v": (24, False), "go": (24, False), "run": (24, False)}
MTP_MODES = ("m1", "m2", "u", "w", "v", "go", "run")
TEAMS = ("z16", "24", "ab", "r", *MTP_MODES)


def expand_shortcut(args):
    if args.mode == "f":
        require(not (args.plain or args.single), "f is the dual-node 16-thread approximate mode")
        args.mode, args.fast = "16", True


def configuration(args):
    require(not (getattr(args, "v3", False) or getattr(args, "base", False)) or args.mode == "run",
            "--v3 and --base are for run/check only")
    previous = getattr(args, "previous", False)
    partial = getattr(args, "old_pair", False) or getattr(args, "old_pages", False)
    require(not (previous or partial) or (args.mode == "run" and not getattr(args, "base", False)),
            "--previous, --old-pair and --old-pages require run/check without --base")
    require(not (previous and partial), "--previous already restores both v0.1.19 paths")
    require(not getattr(args, "no_policy", False) or args.mode == "run", "--no-policy applies to run only")
    require(not getattr(args, "standard", False) or args.mode == "go", "--standard applies to go only")
    require(not getattr(args, "old_layout", False) or args.mode == "w", "--old-layout applies to w only")
    require(not getattr(args, "equal", False) or args.mode in ("j","n","t","x",*TEAMS), "--equal applies to j, n, t, x, z16, 24, ab, r, m1, m2, u, w, v, go and run")
    require(not getattr(args, "solo", False) or args.mode == "t", "--solo applies to t only")
    if args.mode in PLAIN_MODES:
        n, single = PLAIN_MODES[args.mode]
        require(not args.single, "use a or a8 for a single node")
        plain = True
    else:
        n = {"s": 2, "d": 4, "8": 8, "16": 16}[args.mode]
        single, plain = args.single, args.plain or args.mode == "s"
    require(not (plain and args.fast), "--fast requires a draft")
    return n, single, plain


def lane_mode(args, plain, features):
    if args.mode in ("go", "run"):
        require(plain and args.n in (32, 96) and args.b1 in ("auto", "neon")
                and not args.ref_prep and not args.ref_head,
                "go and run require 32 or 96 outputs, plain NEON and default head")
        return "fixed"
    if args.mode in ("m","j","n","t","x",*TEAMS):
        require(plain and args.b1 in ("auto", "neon") and args.n == 32
                and not args.ref_prep and (not args.ref_head or args.mode == "v"),
                "m, j, n, t, x, z16, 24, ab, r, m1, m2, u, w and v require a 32-token limit, plain NEON and default preparation")
        return "fixed"
    if args.mode == "k":
        require(plain and args.b1 == "auto" and args.n == 32 and "sve2" in features,
                "k needs SVE2, --b1 auto and a 32-token limit")
        return "trial"
    if args.lane:
        require(plain and args.b1 != "legacy", "--lane needs plain mode and --b1 auto or neon")
        return "fixed"
    return None


def placement_env(dual, system_pages):
    if not dual:
        return {}
    opts = {"NB_NODES": "0,1"}
    if not system_pages:
        opts["NB_BASE_PAGES"] = "1"
    return opts


def repeat_report(reports, limit=32):
    require(len(reports) == 3, "need three completed generations")
    outputs = set()
    speeds = []
    for i, lines in enumerate(reports, 1):
        def row(key):
            match = [line for line in lines if line.startswith(key + " ")]
            require(len(match) == 1, "missing or duplicate " + key)
            return match[0]

        def value(key, name):
            match = re.search(r"(?:^| )" + name + r"=([^ ]+)", row(key))
            require(match is not None, "missing " + key + " " + name)
            return match.group(1)

        net = int(value("PLAIN", "net"))
        seconds = float(value("PLAIN", "all"))
        require(0 < seconds < 121 and 0 <= net <= limit, "invalid timing")
        digest = row("DIGEST").split()[-1]
        outputs.add((net, value("PLAIN", "eos"), digest))
        speeds.append(net / seconds)
        slow = [line for line in lines if line.startswith("STALL gt40 ")]
        print("TEST", i, "net=%d tps=%.3f" % (net, speeds[-1]),
              "ms=%.3f" % (1000*seconds), "top1=" + value("MTP","top1"),
              "pair_ms=" + value("VERIFY","pair_ms"), "digest=" + digest)
        if any(x.startswith("LIVE ") for x in lines):
            pairs = int(value("VERIFY", "pairs"))
            singles = int(value("VERIFY", "single"))
            single_ms = singles * float(value("VERIFY", "single_ms"))
            pair_ms = float(value("VERIFY", "pair_ms"))
            # Include the single tail, statistics and driver work. The
            # rounded VERIFY average limits precision to ~1 microsecond.
            cap = pair_ms + (25 * net - 1000 * seconds)/pairs if pairs and net else None
            sched = any(line.startswith("SCHED ") for line in lines)
            print("     WHOLE rounds=%s single_ms=%.2f graph=%s cap_pair_ms=%s over_ms=%+.2f" %
                  (value("LIVE","rounds"),single_ms,value("SCHED","graph_ms") if sched else "-",
                   "%.2f" % cap if cap is not None else "-",1000*seconds - 25*net))
            for line in lines:
                if line.startswith(("FOLD ", "END2END ", "REGION ", "ROUTE ", "STALL le40 ")) or (limit == 96 and line.startswith("SPAN ")):
                    print("     ", line)
            print("     pins=%s local=%s/%s policy=%s gap_ms=%s" %
                  (value("PAGES","pins"),value("NUMA","local"),value("NUMA","sampled"),
                   value("POLICY","local"),value("SCHED","mean_max_gap_ms") if sched else "-"))
            if any(x.startswith("REGION ") for x in lines):
                print("     anon_huge_KiB=" + value("PAGES", "huge_KiB"))
        if slow:
            print("     ", slow[0])
    lo, med, hi = sorted(speeds)
    complete = all(n == limit and eos == "0" for n,eos,_ in outputs)
    same = len(outputs) == 1
    print("CHECK min=%.3f median=%.3f max=%.3f same=%d full=%d all_gt40=%d" %
          (lo, med, hi, same, complete, same and complete and lo > 40), flush=True)
    return same and complete and lo > 40


def repeat_check(cmd, env, mask, timeout, paths, n, limit=32):
    print("Three serial requests. 2 s pause between requests. Ctrl+C stops.", flush=True)
    reports = []
    for i in range(3):
        if i:
            time.sleep(2)
        before = guard(paths, n)
        print("Request", i+1, "/ 3", flush=True)
        reports.append(monitor(cmd, env, mask, timeout, paths, before, compact=True))
        why = stop_reason(snapshot(paths), before)
        require(not why, why)
    repeat_report(reports, limit)

def run(args):
    repeat = args.mode == "check"
    if repeat:
        require(args.n in (32, 96), "check supports a 32- or 96-token limit")
        args.mode = "run"
    expand_shortcut(args)
    paths = levels()
    state = snapshot(paths)
    print(VERSION, platform.machine(), "CPU", state["cpus"], "free MiB", state["avail_mib"],
          "load1", state["load1"], "guard", stop_reason(state) or "ok", flush=True)
    if args.mode == "info":
        print("No inference. s = 2 CPUs. a = 4 local. p = 2+2 plain. d = 2+2 DFlash2.")
        return
    require(os.getuid() != 0, "use a regular account, without sudo")
    arm = platform.machine() in ("arm64", "aarch64")
    features = set(read("/proc/cpuinfo", 32768).split())
    require(arm and {"asimddp", "i8mm", "asimdhp", "fphp"} <= features,
            "needs Linux arm64 with FP16, dotprod and I8MM")
    os.umask(0o077)
    os.nice(10)
    private_dir(HOME)
    lock = os.open(HOME, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == "i":
        for key in (BIN, MAIN, DRAFT, COARSE):
            install(key, args.hf, force=True)
        print("Installed and verified. No inference.")
        return
    smoke = args.mode == "s"
    n, single, plain = configuration(args)
    lane = lane_mode(args, plain, features)
    if args.mode in ("m","j","n","t","x",*TEAMS):
        args.b1 = "neon"
    if args.mode == "m":
        print("PROFILE 4 initial + 8 base + 8 joined + 12 traced, then one FFN read pass", flush=True)
    limit = 8 if smoke else args.n
    ctx = 512 if smoke else args.ctx
    require(1 <= limit <= min(512, ctx-32), "invalid generation length")
    mask, dual = choose(n, single, os.sched_getaffinity(0), *(
        cpus(read("/sys/devices/system/node/node%d/cpulist" % i)) for i in (0, 1)))
    guard(paths, n)
    text = "你好" if smoke else "简要介绍一下太阳系的行星。"
    if args.file:
        with open(args.file, "rb") as f:
            raw = f.read(65537)
        require(len(raw) <= 65536, "input exceeds 64 KiB")
        text = raw.decode("utf-8-sig")
    elif args.prompt is not None:
        text = args.prompt
    prompt = render(text)
    print("cpu", ",".join(map(str, mask)), "ctx", ctx, "max", limit,
          "plain" if plain else ("approx gap5" if args.fast else "DFlash2 gap0"),
          "B1", args.b1, "SVE2", "sve2" in features, "lane", lane or "off", flush=True)
    if args.mode in ("t","x",*TEAMS):
        print("T32 experimental 3-bit weights, output may change. First use downloads 1.38 GB extra.", flush=True)
    if args.mode == "x":
        print("FAST3 B1, no lookup. Post-run STREAM and HOT checks excluded from decode.", flush=True)
    if args.mode in MTP_MODES:
        desc = {"m2": "sample pairs every third eligible round", "m1": "high-confidence pairs only",
                "run": ("MTP v3" if args.v3 else "MTP v4") +
                       (" + v0.1.18 operators." if args.base else " + v0.1.19 operators." if args.previous else
                        (" + original B2" if args.old_pair else " + streaming B2") +
                        (" + original placement." if args.old_pages else " + per-shard page hints.")),
                "go": "MTP v3 + paired decode from first output. No warm or single controls. " +
                      ("Standard packing." if args.standard else "Fused RMS packing + balanced QKV."),
                "v": "MTP v3 + joint I8MM vocabulary. 4 warm + 6 single controls + continuous pairs.",
                "w": "MTP v3 + native I8MM layout. 4 warm + 6 single controls + continuous pairs.",
                "u": "4 warm + 6 single controls + continuous pairs. PAIRED excludes controls."}[args.mode]
        if args.mode == "w" and args.old_layout:
            desc = "MTP v3 + original T32 layout. 4 warm + 6 single controls + continuous pairs."
        if args.mode == "v" and args.ref_head:
            desc = "MTP v3 + reference sequential vocabulary. 4 warm + 6 single controls + continuous pairs."
        print("MTP 12+12 CPU, 1 extra candidate, full target verification,", desc, flush=True)
    elif args.mode == "r":
        print("RELAY 12+12 CPU only. Baseline decode, then first-loop proposals and paired projection replay. MODEL is an estimate.", flush=True)
    elif args.mode in TEAMS:
        print("TEAM", n//2, "+", n//2, "T32 CPU only, no draft or lookup. One decode, no follow-up sweeps.", flush=True)
    if args.mode == "ab":
        print("AB 12+12. MATCH compares v0.1.8 path and v0.1.11 prefix path after four warm-up tokens. RATE is mixed.", flush=True)
    if args.mode == "24":
        print("Prefix kernels only. RATE = steady, PLAIN = full decode. Use ab for MATCH.", flush=True)
    checkpoint = {"run": MTP3 if args.v3 else MTP4, "go": MTP3, "v": MTP3, "w": MTP3, "u": MTP2}.get(args.mode, MTP)
    for key in [BIN, MAIN] + ([T32] if args.mode in ("t","x",*TEAMS) else []) + ([checkpoint] if args.mode in MTP_MODES else []) + ([] if plain else [DRAFT]) + ([COARSE] if args.fast else []):
        install(key, args.hf)
    timeout = 45 if smoke else (120 if ctx <= 2048 else 180)
    with tempfile.NamedTemporaryFile(dir=HOME) as f:
        f.write(prompt.encode())
        f.flush()
        env = dict(LC_ALL="C", NB_K="16", NB_V="16", NB_SLACK="0", NB_RP="1.05",
                   NB_DRP="1.05", NB_TRIM="1", NB_DROP="1", NB_LAZY="1", NB_FLAT="1",
                   NB_N2_B1=args.b1, NB_PROMPT=f.name, NB_PRINT="1")
        env.update(placement_env(dual, args.system_pages))
        if args.mode == "m":
            env["NB_METER"] = "1"
        if args.mode in ("j","n","t","x",*TEAMS):
            env["NB_TUNE"] = "1"
            if args.mode in ("t","x",*TEAMS):
                env["NB_T32"] = str(HOME / T32)
            if args.mode in ("x", *TEAMS):
                env["NB_FAST3"] = "1"
            if args.mode in TEAMS:
                env["NB_TEAM"] = "1"
            if args.mode in MTP_MODES:
                env["NB_MTP"] = str(HOME / checkpoint)
                if args.mode in ("u", "w", "v", "go", "run"):
                    env["NB_CONTINUOUS"] = "1"
                if args.mode in ("go", "run"):
                    env["NB_LIVE"] = "1"
                    if args.mode == "run":
                        env["NB_RUN18"] = "1"
                        if not args.base:
                            env["NB_RUN19"] = "1"
                            if not args.previous:
                                env["NB_RUN20"] = "1"
                                if args.old_pair:
                                    env["NB_OLD_PAIR"] = "1"
                                if args.old_pages:
                                    env["NB_OLD_PAGES"] = "1"
                        if args.no_policy:
                            env["NB_NO_POLICY"] = "1"
                    if args.standard:
                        env["NB_NO_FRONT"] = "1"
                if args.mode in ("v", "go", "run"):
                    env["NB_JOINT"] = "1"
                if args.mode in ("w", "v", "go", "run"):
                    env["NB_MTP3" if args.old_layout else "NB_NATIVE_PAIR"] = "1"
                if args.mode == "m2":
                    env["NB_MTP_TRIAL"] = "1"
            if args.mode == "r":
                env["NB_RELAY"] = "1"
            if args.mode in ("24","ab"):
                env["NB_DUAL_OPT"] = "1"
                env["NB_PREFIX"] = "1"
            if args.mode == "ab":
                env["NB_CROSS"] = "1"
            if args.mode == "n" or (args.mode=="t" and not args.solo):
                env["NB_REUSE"] = "1"
            if args.equal:
                env["NB_EQUAL"] = "1"
        if lane:
            env["NB_LANE"] = lane
        if args.ref_prep:
            env["NB_REF_PREP"] = "1"
        if args.ref_head:
            env["NB_REF_HEAD"] = "1"
        t = str(n)
        cmd = [str(HOME/BIN), "-m", str(HOME/MAIN), "-c", str(ctx), "-b", str(ctx),
               "-ub", "128", "-ngl", "0", "-t", t, "-tb", t, "-fa", "on", "--temp", "0",
               "--repeat-penalty", "1", "--fit", "off", "-n", str(limit), "--offline"]
        if plain:
            env["NB_PLAIN"] = "1"
        else:
            cmd.extend(["-md", str(HOME/DRAFT), "--spec-type", "draft-dflash2",
                        "--spec-draft-n-max", "7", "--spec-draft-n-min", "0",
                        "-ngld", "0", "-td", t, "-tbd", t])
            env["NB_DENSE8"] = "1"
            if n == 8:
                env["NB_D8_LAYOUT"] = "1"
            if args.fast:
                env.update(NB_COARSE=str(HOME/COARSE), NB_KEEP="2048", NB_SLACK="5")
        if repeat:
            return repeat_check(cmd, env, mask, timeout, paths, n, limit)
        print("Running once. Ctrl+C stops. Timeout", timeout, "s", flush=True)
        monitor(cmd, env, mask, timeout, paths, guard(paths, n))


def interrupted(sig, frame):
    raise KeyboardInterrupt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", default="info", choices=["info","i","check","s","d","8","16","f",*PLAIN_MODES],
                   help="f is 16 --fast, k compares NEON/SVE2, m profiles decode, j fused G256, n adds lookup, t uses T32 and lookup, x runs fast T32 with checks, 24 runs the optimized path, ab compares old/new at 12+12, z16 runs 8+8, r probes cross-position sharing at 12+12, m1 runs gated MTP, m2 samples paired verification, u runs continuous pairs with the second head skipped on rejection, w runs MTP v3 with I8MM weight packing and per-outcome timing, v shares both vocabulary projections and records worker CPU time, go attempts verified pairs immediately, run uses channel-wise packing and private FFN, check runs three serial run requests of up to 32 or 96 outputs each")
    p.add_argument("--solo", action="store_true", help="t only, disable history proposals")
    p.add_argument("--equal", action="store_true", help="j/n/t/x/z16/24/ab/r/m1/m2/u/w/v/go/run, keep 50:50 row and page placement")
    p.add_argument("--system-pages", action="store_true", help="retain the system THP policy on dual-node repack buffers")
    p.add_argument("--hf", action="store_true", help="fetch whole weights from Hugging Face")
    p.add_argument("--single", action="store_true", help="place all workers on node 0")
    p.add_argument("--fast", action="store_true", help="approximate shortlist + draft acceptance, changes answers")
    p.add_argument("--plain", action="store_true", help="use main model alone")
    p.add_argument("--lane", action="store_true", help="use indexed SDOT layout for plain mode")
    p.add_argument("--ref-prep", action="store_true", help="restore original activation packing")
    p.add_argument("--ref-head", action="store_true", help="use sequential vocabulary scoring in v or restore the eight-worker fast shortlist in f")
    p.add_argument("--previous", action="store_true", help="run/check only, restore v0.1.19 operators, pages and timers")
    p.add_argument("--old-pair", action="store_true", help="run/check only, keep v0.1.19 paired projections")
    p.add_argument("--old-pages", action="store_true", help="run/check only, keep v0.1.19 memory policy and page hints")
    p.add_argument("--base", action="store_true", help="run/check only, keep v0.1.18 kernels")
    p.add_argument("--v3", action="store_true", help="run/check only, use MTP v3 with the selected kernels")
    p.add_argument("--no-policy", action="store_true", help="run/check only, skip both explicit MPOL_LOCAL requests")
    p.add_argument("--standard", action="store_true", help="go only, retain v0.1.16 activation packing and Q/K/V ownership")
    p.add_argument("--old-layout", action="store_true", help="w only, use MTP v3 without the new T32 weight order")
    p.add_argument("--b1", choices=["auto", "neon", "legacy"], default="auto")
    p.add_argument("--ctx", type=int, default=1024, choices=[512,1024,2048,4096,8192])
    p.add_argument("-n", type=int, default=32)
    src = p.add_mutually_exclusive_group()
    src.add_argument("-p", "--prompt")
    src.add_argument("-f", "--file", help="UTF-8 user message")
    for sig in [signal.SIGHUP, signal.SIGTERM]:
        signal.signal(sig, interrupted)
    try:
        run(p.parse_args())
    except KeyboardInterrupt:
        sys.exit("Stopped.")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit("STOP " + str(exc))


if __name__ == "__main__":
    main()
