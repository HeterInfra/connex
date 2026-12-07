# SPDX-License-Identifier: Apache-2.0
"""Weight registry: the control plane of elastic weight sync.

It knows the latest published version and its manifest, which members
(rollout engines, by logical id) are alive and at which version, and who
holds a full copy of each version and can serve it. ``assign`` hands a
subscriber a source with spare fan-out, which turns the broadcast into a
tree that grows as members finish: the trainer serves the first ``fanout``
readers, each finished reader serves ``fanout`` more, and so on.

Chunk relay (``chain``, default on, env CONNEX_RL_CHAIN=0 turns it off): a
member that starts pulling registers as a *partial* holder (``begin``) and
reports how many leading bytes it has (``progress``). A reader that would
otherwise share a source with another reader is put behind a partial holder
nobody reads from yet, and reads each chunk once that holder has it
(``wait_progress``). All readers starting at once then form a chain behind
the trainer, so the trainer sends the model once, not once per reader. A
partial holder serves one reader; it never serves one of its own upstream
sources (no cycles).

``WeightRegistry`` is the in-process object; ``RegistryServer`` serves it
over HTTP/JSON (stdlib only, so it also works inside engine worker
processes) and ``RegistryClient`` has the same methods.
"""
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def closeness(a, b):
    """Common prefix length of two places ([host, PCIe path...])."""
    n = 0
    for x, y in zip(a or (), b or ()):
        if x != y:
            break
        n += 1
    return n

PUBLISHER = "trainer"


class WeightRegistry:
    def __init__(self, fanout=2, member_ttl_s=10.0, chain=None):
        self.fanout = fanout
        if chain is None:
            chain = os.environ.get("CONNEX_RL_CHAIN", "1").lower() not in ("0", "false", "no")
        self.chain = chain
        self.ttl = member_ttl_s
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.latest = None          # {"version", "manifest"}
        # version -> {member: {"url","addr","load","publisher","ipc","upto"}};
        # "upto" is None for a full copy, else the bytes a partial holder has
        self.holders = {}
        self.members = {}           # member -> {"url","version","last_seen"}
        self.events = []            # (t, kind, member, detail) for observability
        self.reading = {}           # reader member -> [(version, source)] it was assigned
        self.stale = set()          # (reader, version, source): source overwritten mid-read

    def _ev(self, kind, member, detail=None):
        self.events.append((time.time(), kind, member, detail))
        del self.events[:-1000]

    # -- membership -------------------------------------------------------------
    def join(self, member, url=""):
        with self.lock:
            self.members[member] = {"url": url, "version": None, "last_seen": time.time()}
            self._ev("join", member)
            return {"latest": self.latest["version"] if self.latest else None}

    def heartbeat(self, member):
        with self.lock:
            if member in self.members:
                self.members[member]["last_seen"] = time.time()
                return {"ok": True}
            return {"ok": False}

    def leave(self, member, reason="leave"):
        with self.cv:
            self.members.pop(member, None)
            # a reader that died mid-pull never releases its sources: give the
            # load back, or the publisher / peers would wait for it forever
            for version, source in self.reading.pop(member, []):
                self._release(version, source)
            self.stale = {x for x in self.stale if x[0] != member}
            for hs in self.holders.values():
                hs.pop(member, None)
            self._ev(reason, member)
            self.cv.notify_all()
            return {"ok": True}

    def expire(self):
        now = time.time()
        with self.lock:
            dead = [m for m, i in self.members.items() if now - i["last_seen"] > self.ttl]
        for m in dead:
            self.leave(m, "expired")
        return dead

    # -- versions ---------------------------------------------------------------
    def publish(self, version, manifest, url, addr, ipc=None, place=None):
        with self.cv:
            if self.latest and version <= self.latest["version"]:
                raise ValueError(f"version {version} <= latest {self.latest['version']}")
            self.latest = {"version": version, "manifest": manifest}
            self.holders[version] = {PUBLISHER: {"url": url, "addr": addr, "load": 0,
                                                 "publisher": True, "ipc": ipc, "upto": None,
                                                 "place": place}}
            for v in [v for v in self.holders if v < version - 1]:
                del self.holders[v]
            self._ev("publish", PUBLISHER, version)
            self.cv.notify_all()
            return {"ok": True}

    def get_latest(self, wait_newer_than=None, timeout=0.0):
        with self.cv:
            if wait_newer_than is not None:
                self.cv.wait_for(lambda: self.latest and self.latest["version"] > wait_newer_than,
                                 timeout=timeout)
            return self.latest

    def assign(self, version, member, exclude=(), place=None):
        """Pick a source for ``member`` to read ``version`` from. ``place``:
        where the reader sits (``connex.cudaipc.gpu_place`` behind its host)."""
        with self.lock:
            hs = {m: h for m, h in self.holders.get(version, {}).items()
                  if m != member and m not in exclude}
            full = {m: h for m, h in hs.items() if h.get("upto") is None}
            # partial holders: one reader each, never one of our own upstreams
            part = {m: h for m, h in hs.items()
                    if h.get("upto") is not None and h["load"] == 0
                    and not self._upstream_of(version, m, member)} if self.chain else {}
            if not full and not part:
                return None
            # 0: a peer with a full copy and spare fan-out (keeps load off the
            #    trainer); 1: the trainer while nobody reads from it, or a free
            #    partial holder (chain behind it rather than share a source),
            #    whichever is closest to the reader (same PCIe switch > same
            #    socket > same host); on a tie, a partial holder closer to the
            #    trainer than the reader is, so the trainer stays free for a
            #    reader near it, else the trainer; 3: any full copy with spare
            #    fan-out; 4: the least loaded one
            tplace = (self.holders.get(version, {}).get(PUBLISHER) or {}).get("place")

            def key(item):
                m, h = item
                if h.get("upto") is not None:
                    return (1, -closeness(place, h.get("place")),
                            -closeness(h.get("place"), tplace), 1, 0)
                spare = h["load"] < self.fanout
                if spare and not h["publisher"]:
                    return (0, h["load"], 0, 0, 0)
                if h["publisher"] and h["load"] == 0:
                    near = closeness(place, h.get("place"))
                    return (1, -near, -near, 0, 0)
                return (3 if spare else 4, h["load"], 0, 0, 0)
            m, h = min({**full, **part}.items(), key=key)
            h["load"] += 1
            self.reading.setdefault(member, []).append((version, m))
            # "ipc": the source's CUDA IPC handle (connex.cudaipc), for readers
            # on the same host; opaque to the registry. "partial": the source
            # is still receiving; read a byte only once wait_progress covers it
            return {"member": m, "url": h["url"], "addr": h["addr"], "ipc": h.get("ipc"),
                    "partial": h.get("upto") is not None}

    def _upstream_of(self, version, member, target):
        """True if ``target`` is (transitively) a source ``member`` reads
        ``version`` from: chaining ``target`` behind ``member`` would loop."""
        seen, todo = set(), [member]
        while todo:
            x = todo.pop()
            if x == target:
                return True
            if x in seen:
                continue
            seen.add(x)
            todo += [src for v, src in self.reading.get(x, []) if v == version]
        return False

    # -- chunk relay ------------------------------------------------------------
    def begin(self, version, member, url, addr, ipc=None, place=None):
        """``member`` starts (or restarts) receiving ``version`` into the
        arena at ``addr`` and will serve its leading bytes as they land.
        Readers already on an earlier attempt are told their read is stale."""
        with self.cv:
            hs = self.holders.get(version)
            if hs is None or not self.chain:
                return {"ok": False}
            old = hs.get(member)
            if old is not None and old["load"]:
                self._invalidate(version, member)
            hs[member] = {"url": url, "addr": addr, "load": old["load"] if old else 0,
                          "publisher": False, "ipc": ipc, "upto": 0, "place": place}
            self.cv.notify_all()
            return {"ok": True}

    def progress(self, version, member, upto):
        with self.cv:
            h = self.holders.get(version, {}).get(member)
            if h is not None and h.get("upto") is not None and upto > h["upto"]:
                h["upto"] = upto
                self.cv.notify_all()
            return {"ok": h is not None}

    def wait_progress(self, version, source, beyond, timeout=2.0):
        """Wait (bounded) until ``source`` holds more than ``beyond`` bytes
        of ``version``. Returns {"upto": n} (None: full copy) or
        {"gone": True} once it stopped serving (failed, left, retracted)."""
        def state():
            h = self.holders.get(version, {}).get(source)
            if h is None:
                return {"gone": True}
            if h.get("upto") is None or h["upto"] > beyond:
                return {"upto": h.get("upto")}
            return None
        with self.cv:
            self.cv.wait_for(lambda: state() is not None, timeout=timeout)
            return state() or {"upto": self.holders[version][source]["upto"]}

    def _release(self, version, source):
        h = self.holders.get(version, {}).get(source)
        if h and h["load"] > 0:
            h["load"] -= 1

    def release(self, version, source, member=None):
        with self.cv:
            if member is not None:
                rs = self.reading.get(member, [])
                if (version, source) not in rs:
                    return {"ok": True}         # already released (e.g. by leave)
                rs.remove((version, source))
                if not rs:
                    self.reading.pop(member, None)
            self._release(version, source)
            self.cv.notify_all()
            if member is not None and (member, version, source) in self.stale:
                self.stale.discard((member, version, source))
                return {"ok": True, "stale": True}
            return {"ok": True}

    def _invalidate(self, version, source):
        """``source`` overwrites its copy of ``version`` while readers are still
        assigned to it: their bytes may be torn, tell them on release."""
        for reader, rs in self.reading.items():
            for v, src in rs:
                if src == source and (version is None or v == version):
                    self.stale.add((reader, v, src))

    def report_failure(self, version, source, reporter):
        """``reporter`` could not read from ``source``: stop handing it out."""
        with self.cv:
            h = self.holders.get(version, {})
            if source in h and not h[source]["publisher"]:
                del h[source]
            self._ev("source_failed", source, {"version": version, "by": reporter})
            self.cv.notify_all()
            return {"ok": True}

    def retract(self, member, timeout=5.0):
        """``member`` is about to overwrite its arena: stop serving and wait
        (bounded) until nobody is reading from it."""
        with self.cv:
            def busy():
                return sum(h[member]["load"] for h in self.holders.values() if member in h)
            if not self.cv.wait_for(lambda: busy() == 0, timeout=timeout):
                self._invalidate(None, member)
            for hs in self.holders.values():
                hs.pop(member, None)
            return {"ok": True}

    def wait_idle(self, version, member=PUBLISHER, timeout=5.0, retire=False):
        """Wait (bounded) until nobody reads ``version`` from ``member``.
        ``retire``: ``member`` is about to overwrite that copy, so stop
        handing it out too (else a reader assigned after the wait, e.g. one
        that re-reads after a stale read, would read torn bytes unnoticed)."""
        with self.cv:
            ok = self.cv.wait_for(
                lambda: self.holders.get(version, {}).get(member, {"load": 0})["load"] == 0,
                timeout=timeout)
            if not ok:
                self._invalidate(version, member)
            if retire:
                self.holders.get(version, {}).pop(member, None)
            return {"ok": bool(ok)}

    def done(self, version, member, url, addr, hold=True, ipc=None, place=None):
        """``member`` has applied ``version``; with ``hold`` it keeps a full
        copy and serves it."""
        with self.cv:
            if member not in self.members:
                self.members[member] = {"url": url, "version": None, "last_seen": time.time()}
            self.members[member].update(version=version, last_seen=time.time())
            if hold and version in self.holders:
                old = self.holders[version].get(member)    # a partial copy may have readers
                self.holders[version][member] = {"url": url, "addr": addr,
                                                 "load": old["load"] if old else 0,
                                                 "publisher": False, "ipc": ipc, "upto": None,
                                                 "place": place or (old or {}).get("place")}
            elif version in self.holders:
                self.holders[version].pop(member, None)
            self._ev("applied", member, version)
            self.cv.notify_all()
            return {"ok": True}

    def status(self):
        with self.lock:
            return {"latest": self.latest["version"] if self.latest else None,
                    "members": {m: i["version"] for m, i in self.members.items()},
                    "holders": {str(v): {m: h["load"] for m, h in hs.items()}
                                for v, hs in self.holders.items()}}

    def wait_all(self, version, timeout=60.0):
        with self.cv:
            return self.cv.wait_for(
                lambda: all(i["version"] == version for i in self.members.values()),
                timeout=timeout)


_METHODS = {"join", "heartbeat", "leave", "expire", "publish", "get_latest", "assign",
            "release", "report_failure", "retract", "wait_idle", "done", "status", "wait_all",
            "begin", "progress", "wait_progress"}


class RegistryServer:
    def __init__(self, registry=None, host="0.0.0.0", port=0, expire_interval=1.0):
        self.reg = registry or WeightRegistry()
        reg = self.reg

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                name = self.path.strip("/")
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                try:
                    if name not in _METHODS:
                        raise KeyError(name)
                    out, code = {"result": getattr(reg, name)(**body)}, 200
                except Exception as e:  # report to the client
                    out, code = {"error": f"{type(e).__name__}: {e}"}, 400
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer((host, port), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self.httpd.serve_forever, daemon=True),
                         threading.Thread(target=self._expire_loop, args=(expire_interval,),
                                          daemon=True)]
        for t in self._threads:
            t.start()

    def _expire_loop(self, every):
        while not self._stop.wait(every):
            self.reg.expire()

    def close(self):
        self._stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


class RegistryClient:
    """Same methods as WeightRegistry, over HTTP."""

    def __init__(self, url, timeout=120.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        # cluster-internal: never go through an HTTP(S)_PROXY from the env
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def __getattr__(self, name):
        if name not in _METHODS:
            raise AttributeError(name)

        def call(**kw):
            req = urllib.request.Request(f"{self.url}/{name}", data=json.dumps(kw).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with self._open(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["result"]
            except urllib.error.HTTPError as e:
                body = e.read()
                try:
                    msg = json.loads(body).get("error")
                except ValueError:
                    msg = f"HTTP {e.code}: {body[:200]!r}"
                raise RuntimeError(msg) from None
        return call
