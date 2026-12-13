#!/usr/bin/env python
"""EXP-v0.3-02: per-request fail-closed integrity check candidates (Linux; CPU only, no model needed).

  python benchmarks/exp_v03_integrity.py --files a.safetensors b.safetensors ... [--reqs 100] [--json out.json]

Each candidate does a full verify once at "mount" (digest vs the signed manifest) and then a per-request check().
A check() that raises = HTTP 503 (fail closed). Candidates:
  sha256        v0.2 baseline: hash the whole file on every request
  blake3        hash the whole file with BLAKE3 (SIMD, multi-threaded) on every request
  stat_inotify  stat (st_ino, st_mtime_ns, st_size) + non-blocking inotify watch; any change -> full re-verify
  memfd         verified bytes copied into a sealed memfd (F_SEAL_WRITE|SHRINK|GROW|SEAL); serving reads the sealed
                copy; the disk file is checked with the same stat triple so operator updates are picked up
  *+ctime       the same two with st_ctime_ns added to the stat tuple (utime() cannot set ctime back)
Fault matrix (cartridge hot): 1 in-place byte flip, 2 flip + mtime restored with os.utime, 3a truncate, 3b delete,
4 valid atomic os.replace (manifest digest updated) -> must serve the NEW bytes, 5 flip via mmap(MAP_SHARED) write
(no IN_MODIFY event, mtime only updated at writeback).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import mmap
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time

try:
    import blake3
except ImportError:  # the blake3 candidate is skipped without it
    blake3 = None


class Tampered(Exception):
    """check() failed: the proxy returns HTTP 503 and generates nothing."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def blake3_file(path: str) -> str:
    return blake3.blake3(max_threads=blake3.blake3.AUTO).update_mmap(path).hexdigest()


# ---- inotify via libc (no extra dependency) ---------------------------------------------------------------
IN_MODIFY, IN_ATTRIB, IN_MOVE_SELF, IN_DELETE_SELF, IN_Q_OVERFLOW = 0x2, 0x4, 0x800, 0x400, 0x4000
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True) if sys.platform.startswith("linux") else None


class Inotify:
    def __init__(self):
        self.fd = _libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.wd = None

    def watch(self, path: str) -> None:
        if self.wd is not None:
            _libc.inotify_rm_watch(self.fd, self.wd)
        self.wd = _libc.inotify_add_watch(self.fd, path.encode(), IN_MODIFY | IN_ATTRIB | IN_DELETE_SELF | IN_MOVE_SELF)
        if self.wd < 0:
            raise OSError(ctypes.get_errno(), "inotify_add_watch")

    def drain(self) -> bool:
        """True if any event (or a queue overflow) arrived since the last drain."""
        seen = False
        while True:
            try:
                buf = os.read(self.fd, 4096)
            except BlockingIOError:
                return seen
            seen = seen or bool(buf)

    def close(self):
        os.close(self.fd)


# ---- candidates --------------------------------------------------------------------------------------------
class Manifest:
    """Stands in for the signed manifest row: path + expected digests (updated by the compactor on os.replace)."""

    def __init__(self, path):
        self.path, self.sha256, self.blake3 = path, sha256_file(path), blake3_file(path) if blake3 else None


class Sha256:
    name = "sha256"

    def __init__(self, m: Manifest):
        self.m = m

    def mount(self):
        self.check()

    def check(self):
        if not os.path.exists(self.m.path) or sha256_file(self.m.path) != self.m.sha256:
            raise Tampered

    def served_bytes(self):
        return open(self.m.path, "rb").read()


class Blake3(Sha256):
    name = "blake3"

    def check(self):
        if not os.path.exists(self.m.path) or blake3_file(self.m.path) != self.m.blake3:
            raise Tampered


class StatInotify:
    name = "stat_inotify"
    with_ctime = False

    def __init__(self, m: Manifest):
        self.m, self.ino = m, Inotify()

    def _stat(self):
        st = os.stat(self.m.path)
        t = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        return t + (st.st_ctime_ns,) if self.with_ctime else t

    def mount(self):  # full verify, then arm the cheap checks
        if not os.path.exists(self.m.path) or blake3_file(self.m.path) != self.m.blake3:
            raise Tampered
        self.ino.watch(self.m.path)
        self.ino.drain()
        self.st = self._stat()

    def check(self):
        try:
            changed = self.ino.drain() or self._stat() != self.st
        except FileNotFoundError:
            raise Tampered
        if changed:  # dirty: re-verify against the manifest before serving
            self.mount()

    def served_bytes(self):
        return open(self.m.path, "rb").read()


class StatInotifyCtime(StatInotify):
    name = "stat_inotify+ctime"
    with_ctime = True


class Memfd:
    name = "memfd"
    with_ctime = False
    SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL \
        if hasattr(fcntl, "F_SEAL_WRITE") else 0

    def __init__(self, m: Manifest):
        self.m, self.fd = m, None

    def _stat(self):
        st = os.stat(self.m.path)
        t = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        return t + (st.st_ctime_ns,) if self.with_ctime else t

    def mount(self):
        data = open(self.m.path, "rb").read() if os.path.exists(self.m.path) else None
        if data is None or blake3.blake3(data).hexdigest() != self.m.blake3:
            raise Tampered
        fd = os.memfd_create("kvc-cartridge", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        os.write(fd, data)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, self.SEALS)
        if self.fd is not None:
            os.close(self.fd)
        self.fd, self.st = fd, self._stat()

    def check(self):
        try:
            if self._stat() != self.st:
                self.mount()
        except FileNotFoundError:
            raise Tampered

    def served_bytes(self):
        return os.pread(self.fd, os.fstat(self.fd).st_size, 0)


class MemfdCtime(Memfd):
    name = "memfd+ctime"
    with_ctime = True


# ---- attacks -----------------------------------------------------------------------------------------------
def flip(path):
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))


def flip_keep_mtime(path):
    st = os.stat(path)
    flip(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def flip_mmap(path):
    with open(path, "r+b") as f, mmap.mmap(f.fileno(), 0) as mm:
        mm[len(mm) // 2] ^= 1  # no write() syscall: no IN_MODIFY; no msync/flush before the next request


def truncate(path):
    os.truncate(path, os.path.getsize(path) // 2)


def delete(path):
    os.remove(path)


ATTACKS = [("1 in-place flip", flip), ("2 flip + mtime restored", flip_keep_mtime), ("3a truncate", truncate),
           ("3b delete", delete), ("5 mmap(MAP_SHARED) flip", flip_mmap)]


def fault_matrix(cls, src: str, work: str) -> dict:
    out = {}
    for label, attack in ATTACKS:
        path = os.path.join(work, "c.safetensors")
        shutil.copyfile(src, path)
        v = cls(Manifest(path))
        v.mount()
        for _ in range(3):
            v.check()  # hot
        attack(path)
        try:
            v.check()
            out[label] = "MISSED (served 200)"
        except Tampered:
            out[label] = "503"
    # 4: valid atomic replace by the compactor -> manifest row updated -> must serve the new bytes with 200
    path = os.path.join(work, "c.safetensors")
    shutil.copyfile(src, path)
    m = Manifest(path)
    v = cls(m)
    v.mount()
    v.check()
    new = os.path.join(work, "new.tmp")
    data = bytearray(open(src, "rb").read())
    data[-1] ^= 0xFF  # different, still a "valid" artifact because the manifest is updated to it
    open(new, "wb").write(bytes(data))
    nm = Manifest(new)
    os.replace(new, path)
    m.sha256, m.blake3 = nm.sha256, nm.blake3
    try:
        v.check()
        out["4 valid os.replace"] = "200, new bytes" if v.served_bytes() == bytes(data) else "200, STALE bytes"
    except Tampered:
        out["4 valid os.replace"] = "503 (false alarm)"
    if hasattr(v, "ino"):
        v.ino.close()
    return out


def latency(cls, src: str, work: str, reqs: int) -> dict:
    path = os.path.join(work, "c.safetensors")
    shutil.copyfile(src, path)
    m = Manifest(path)
    t = time.perf_counter()
    v = cls(m)
    v.mount()
    mount_ms = (time.perf_counter() - t) * 1000
    xs = []
    for _ in range(reqs):
        t = time.perf_counter()
        v.check()
        xs.append((time.perf_counter() - t) * 1000)
    xs.sort()
    if hasattr(v, "ino"):
        v.ino.close()
    return {"median_ms": statistics.median(xs), "p99_ms": xs[min(len(xs) - 1, int(0.99 * len(xs)))],
            "mount_ms": mount_ms}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True, help="label=path.safetensors")
    ap.add_argument("--reqs", type=int, default=100)
    ap.add_argument("--json")
    a = ap.parse_args()
    if not sys.platform.startswith("linux"):
        sys.exit("Linux only (inotify, memfd_create); on other hosts the proxy should fall back to per-request blake3")
    cands = [Sha256] + ([Blake3, StatInotify, StatInotifyCtime, Memfd, MemfdCtime] if blake3 else [])
    files = [f.split("=", 1) for f in a.files]
    res = {"latency": {}, "faults": {}}
    with tempfile.TemporaryDirectory() as work:
        for cls in cands:
            res["faults"][cls.name] = fault_matrix(cls, files[0][1], work)
            for label, path in files:
                res["latency"].setdefault(cls.name, {})[label] = latency(cls, path, work, a.reqs)
    labels = [l for l, _ in files]
    print("## Per-request check latency (ms, median / p99 over", a.reqs, "requests; mount = one-off full verify)\n")
    print("| candidate | " + " | ".join(f"{l} ({os.path.getsize(p) / 2**20:.1f} MB)" for l, p in files) + " |")
    print("|---|" + "---|" * len(files))
    for c, d in res["latency"].items():
        print(f"| {c} | " + " | ".join(f"{d[l]['median_ms']:.3f} / {d[l]['p99_ms']:.3f} (mount {d[l]['mount_ms']:.1f})"
                                     for l in labels) + " |")
    print("\n## Fault injection (cartridge hot; '503' = fail closed)\n")
    attacks = list(next(iter(res["faults"].values())))
    print("| candidate | " + " | ".join(attacks) + " |")
    print("|---|" + "---|" * len(attacks))
    for c, d in res["faults"].items():
        print(f"| {c} | " + " | ".join(d[k] for k in attacks) + " |")
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
