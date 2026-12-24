"""Build or run the NB43 service zipapp. No package installation required."""
import fcntl
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import zipfile

import b

APP = Path("/opt/nb43")
CONFIG = Path("/etc/nb43")
UNITS = Path("/etc/systemd/system")
UNIT = "nb43.service"
COMPACT = "nb43-compact.service"
ARCHIVE = "nb43.pyz"


def build(dest):
    root = Path(__file__).resolve().parent
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("api.py", "b.py", "compare.py", "install.py", "systemd/compact.sh", "systemd/service.conf",
                     "systemd/" + UNIT, "systemd/" + COMPACT, "LICENSE", "NOTICE", "SERVICE.md", "nb43-nginx.conf"):
            z.write(root / name, name)
        z.writestr("__main__.py", "import install\ninstall.main()\n")


def admin(tool, *args, **kw):
    return subprocess.run(["/usr/bin/sudo", "-n", "/usr/bin/" + tool, *args], check=True, **kw)


def deploy(dest, mode, data=None, source=None, expected=None):
    # sudo only writes a staging file in a root-owned directory. Open cache
    # inputs with the invoking user's permissions. Verify before replacement.
    stage = dest.with_name("." + dest.name + ".new")
    args = ("install", "-m", mode, "/dev/stdin", stage)
    if source is not None:
        with source.open("rb") as f:
            admin(*args, stdin=f)
    else:
        expected = hashlib.sha256(data).hexdigest()
        admin(*args, input=data)
    digest = admin("sha256sum", stage, stdout=subprocess.PIPE).stdout.split()[0].decode()
    b.require(digest == expected, "Staging failed for " + dest.name)
    admin("mv", "-fT", stage, dest)


def configure(name, data):
    dest = CONFIG / name
    exists = subprocess.run(["/usr/bin/sudo", "-n", "/usr/bin/test", "-e", dest])
    if exists.returncode == 1:
        deploy(dest, "0600", data=data)
    else:
        exists.check_returncode()


def install(archive):
    import api
    b.require(os.getuid() != 0, "Run as your ordinary user, without sudo")
    b.require(Path("/run/systemd/system").is_dir() and Path("/usr/bin/sudo").is_file(),
              "Requires Debian with systemd and sudo")
    os.umask(0o077)
    api.worker_command(APP, 4096, 4)  # check CPU topology, instructions and memory before downloading
    b.HOME = archive.parent / (".nb43-" + str(os.getuid()))
    b.private_dir(b.HOME)
    lock = os.open(b.HOME, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install_files(archive)
    finally:
        os.close(lock)


def install_files(archive):
    assets = (b.BIN, b.MAIN, b.T32, b.MTP4)
    for name in assets:
        b.install(name, force=True)
    pending = []
    for name in assets:
        dest, spec = APP / name, b.FILES[name]
        if dest.is_file() and dest.stat().st_uid == 0 and dest.stat().st_size == spec["bytes"]:
            with dest.open("rb") as f:
                if b.sha(f, spec["bytes"]) == spec["sha256"]:
                    continue
        pending.append(name)
    need = sum(b.FILES[name]["bytes"] for name in pending) + 128*b.MIB
    b.require(shutil.disk_usage(APP if APP.exists() else APP.parent).free >= need,
              "Need %d MiB free under /opt" % (need // b.MIB))
    print("Installing root-owned files in /opt/nb43 and /etc. "
          "Starting the service requests system-wide memory compaction.", flush=True)
    subprocess.run(["/usr/bin/sudo", "-v"], check=True)
    admin("install", "-d", "-m", "0755", APP)
    admin("install", "-d", "-m", "0700", CONFIG)
    for name in pending:
        deploy(APP / name, "0755" if name == b.BIN else "0644",
               source=b.HOME / name, expected=b.FILES[name]["sha256"])
    deploy(APP / ARCHIVE, "0644", data=archive.read_bytes())
    with zipfile.ZipFile(archive) as package:
        deploy(APP / "compact.sh", "0644", data=package.read("systemd/compact.sh"))
        configure("api-key", ("sk-nb43-" + secrets.token_urlsafe(32) + "\n").encode())
        configure("service.conf", package.read("systemd/service.conf"))
        # Migrate the old shipped default, retaining custom limits, host,
        # port, timeout, key and the compaction opt-out.
        admin("sed", "-i", "s/^NB43_CONTEXT=4096$/NB43_CONTEXT=131072/", CONFIG / "service.conf")
        for name in (COMPACT, UNIT):
            deploy(UNITS / name, "0644", data=package.read("systemd/" + name))
    admin("systemctl", "daemon-reload")
    admin("systemctl", "enable", UNIT)
    admin("systemctl", "restart", UNIT)
    admin("systemctl", "is-active", UNIT)
    print(f"NB43 {b.VERSION} ready. Default http://127.0.0.1:8000/v1  model nb43")
    print("Read the key privately with sudo cat /etc/nb43/api-key")


def main():
    if sys.argv[1:] == ["serve"]:
        import api
        api.serve()
    elif sys.argv[1:] == ["compare"]:
        import compare
        compare.compare()
    elif sys.argv[1:] == ["install"]:
        install(Path(sys.argv[0]).resolve())
    elif len(sys.argv) == 3 and sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: python3 -I nb43.pyz install|compare")


if __name__ == "__main__":
    main()
