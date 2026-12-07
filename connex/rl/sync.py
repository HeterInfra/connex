# SPDX-License-Identifier: Apache-2.0
"""Trainer-side publisher and engine-side subscriber.

Publish (trainer): pack the named tensors of version ``v`` into a registered
arena (double-buffered, so readers of ``v-1`` are never overwritten by
``v+1``), then announce ``v`` with its manifest in the registry.

Pull (engine): ask the registry for a source of ``v``, read the arena in
chunks with one-sided reads, and on a read error (source died or left)
report it, get another source and continue with the remaining chunks. The
trainer always holds ``v``, so a pull completes as long as the trainer is
alive. After the last chunk the subscriber hands the arena to ``apply``
(the engine's ``load_weights``) in one call, then registers as a holder of
``v`` so later pullers can read from it (tree fan-out).

Same host: a source whose arena is GPU memory also publishes its CUDA IPC
handle. A reader on the same host that can open it (``connex.cudaipc.ipc_ok``)
copies GPU to GPU (NVLink or PCIe peer-to-peer) instead of going through the
NIC, and closes the mapping right after the pull, so a dead source's memory
is held at most for one pull. Any failure there falls back to the RDMA read
of the same source. ``CONNEX_RL_CUDA_IPC=0`` always reads over RDMA.
"""
import logging
import os
import threading
import time

import torch

from .registry import PUBLISHER
from .transport import TransferError
from .weights import WeightManifest, pack_into, unpack

log = logging.getLogger("connex.rl")

DEFAULT_CHUNK = 64 << 20
CUDA_IPC = os.environ.get("CONNEX_RL_CUDA_IPC", "1").lower() not in ("0", "false", "no")


class _IpcExports:
    """CUDA IPC handles of this process's arenas, exported once per
    allocation, plus this endpoint's GPU identity file for ipc_ok()."""

    def __init__(self, url):
        self.url = url
        self.published = False
        self.cache = {}     # (data_ptr, nbytes) -> info

    def identity(self, device):
        # only for a GPU arena: a host-arena (or CPU) member stays on RDMA and
        # must not create a CUDA context just for this
        if self.published or not CUDA_IPC or device.type != "cuda":
            return
        from connex.cudaipc import publish_gpu

        publish_gpu(self.url, device)
        self.published = True

    def export(self, t):
        if not (CUDA_IPC and t is not None and t.is_cuda):
            return None
        self.identity(t.device)
        k = (t.data_ptr(), t.numel())
        if k not in self.cache:
            from connex.cudaipc import export_handle

            if len(self.cache) > 8:
                self.cache.clear()
            self.cache[k] = export_handle(t)
        return self.cache[k]


def _stream_sync(t, devices=()):
    """Wait for the work queued so far on the current stream of ``t``'s
    device (not the whole device: the engine's other streams keep running).

    A pinned host ``t`` has no device of its own, but copies to or from it
    with ``non_blocking=True`` are asynchronous: wait on the current stream
    of each of ``devices`` (default: the current device) instead."""
    if t is None:
        return
    if t.is_cuda:
        devices = (t.device,)
    elif torch.cuda.is_available() and t.is_pinned():
        devices = tuple(devices) or (torch.device("cuda", torch.cuda.current_device()),)
    else:
        return
    for d in devices:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(d))
        ev.synchronize()


class WeightPublisher:
    def __init__(self, registry, transport, device="cpu", buffers=2, idle_timeout=30.0):
        self.reg = registry
        self.t = transport
        self.device = torch.device(device)
        # a host arena is pinned when CUDA is there: packing GPU weights into
        # pageable memory is a slower, CPU-blocking copy per tensor
        self.pin = self.device.type == "cpu" and torch.cuda.is_available()
        self.nbuf = buffers
        self.arenas = []        # [(tensor, version)]
        self.manifest = None
        self.version = 0
        self.idle_timeout = idle_timeout
        self.ipc = _IpcExports(transport.url)

    def publish(self, named, version=None):
        """``named``: list of (name, tensor). Returns the new version."""
        named = list(named)
        v = version if version is not None else self.version + 1
        m = WeightManifest.build(v, named)
        if len(self.arenas) < self.nbuf:
            slot = len(self.arenas)
        else:   # reuse the slot of the oldest version
            slot = min(range(self.nbuf), key=lambda i: self.arenas[i][1])
        if slot < len(self.arenas):
            a, old = self.arenas[slot]
            if old is not None:
                ok = self.reg.wait_idle(version=old, member=PUBLISHER,
                                        timeout=self.idle_timeout, retire=True)
                if not (ok or {}).get("ok", True):
                    log.warning("publisher: readers of v%s still active after %.0fs; "
                                "overwriting its arena (they are told their read is stale "
                                "and read again)", old, self.idle_timeout)
            if a.numel() < m.total:
                self.t.unregister(a)
                a = torch.empty(m.total, dtype=torch.uint8, device=self.device,
                                pin_memory=self.pin)
                self.t.register(a)
                self.arenas[slot][0] = a
        else:
            a = torch.empty(m.total, dtype=torch.uint8, device=self.device, pin_memory=self.pin)
            self.t.register(a)
            self.arenas.append([a, None])
        pack_into(a, m, named)
        # the packed bytes must be in the arena before readers are told
        _stream_sync(a, {x.device for _, x in named if x.is_cuda})
        self.arenas[slot][1] = v
        pub = dict(version=v, manifest=m.to_dict(), url=self.t.url, addr=a.data_ptr())
        ipc = self.ipc.export(a)
        if ipc is not None:     # only then: an older registry has no `ipc`
            pub["ipc"] = ipc
        self.reg.publish(**pub)
        self.version, self.manifest = v, m
        return v


class WeightSubscriber:
    """One per engine worker. ``member`` is its logical id in the registry."""

    def __init__(self, registry, transport, member, device="cpu", chunk_bytes=DEFAULT_CHUNK,
                 max_source_failures=16, heartbeat_s=2.0, window=16, arena=None, relay=None):
        """``arena``: where the pulled copy lives, "device" (``device``, the
        default) or "host" (pinned host memory: no second full copy of the
        weights in GPU memory; apply copies host to device). Env
        CONNEX_RL_ARENA. ``relay``: serve the copy to later pullers (default);
        False frees the arena after apply. Env CONNEX_RL_RELAY=0."""
        self.reg = registry
        self.t = transport
        self.member = member
        arena = arena or os.environ.get("CONNEX_RL_ARENA", "device")
        if arena not in ("device", "host"):
            raise ValueError(f"arena must be 'device' or 'host', got {arena!r}")
        if relay is None:
            relay = os.environ.get("CONNEX_RL_RELAY", "1").lower() not in ("0", "false", "no")
        self.relay = relay
        self.pin = arena == "host" and torch.cuda.is_available()
        self.device = torch.device("cpu") if arena == "host" else torch.device(device)
        self.chunk = chunk_bytes
        self.window = window       # chunks in flight per source
        self.max_fail = max_source_failures
        self.arena = None
        self.manifest = None
        self.version = None
        self.stats = {}
        self.ipc = _IpcExports(transport.url)
        self.ipc.identity(self.device)
        self.reg.join(member=member, url=transport.url)
        self._stop = threading.Event()
        if heartbeat_s:
            threading.Thread(target=self._hb, args=(heartbeat_s,), daemon=True).start()

    def _hb(self, every):
        while not self._stop.wait(every):
            try:
                if not self.reg.heartbeat(member=self.member)["ok"]:
                    self.reg.join(member=self.member, url=self.t.url)
            except Exception:  # registry restarting: keep trying
                pass

    def latest(self):
        lt = self.reg.get_latest()
        return None if lt is None else lt["version"]

    def pull(self, version=None):
        """Fetch the latest version (at least ``version``) into the local arena; returns
        the manifest. Does not touch the model."""
        lt = self.reg.get_latest()
        if lt is None:
            raise RuntimeError("no weight version published yet")
        if version is not None and version > lt["version"]:
            lt = self.reg.get_latest(wait_newer_than=version - 1, timeout=60.0)
            if lt["version"] < version:
                raise RuntimeError(f"version {version} not published (latest {lt['version']})")
        # holders keep only the last two versions: an older request is served
        # with the latest one, which the caller sees in the returned manifest
        version, md = lt["version"], lt["manifest"]
        m = WeightManifest.from_dict(md)
        t0 = time.perf_counter()
        # stop serving the old copy before overwriting it
        if self.arena is not None:
            self.reg.retract(member=self.member)
        self.manifest = None      # the arena is about to be overwritten
        for attempt in range(3):
            stale, failures, sources = self._read(version, m)
            if not stale:
                break
            log.warning("%s: a source of v%d overwrote its copy during the read; "
                        "reading again", self.member, version)
        else:
            raise RuntimeError(f"v{version}: sources kept changing during the read")
        self.manifest = m
        self.stats = {"version": version, "bytes": m.total, "pull_s": time.perf_counter() - t0,
                      "sources": sources, "source_failures": failures,
                      "cuda_ipc": self._via_ipc}
        return m

    def _release(self, version, source):
        r = self.reg.release(version=version, source=source, member=self.member)
        return bool((r or {}).get("stale"))

    def _read(self, version, m):
        """Read ``version`` into the arena; returns (stale, failures, sources).
        ``stale``: a source overwrote its copy while assigned to us."""
        if self.arena is None or self.arena.numel() < m.total:
            if self.arena is not None:
                self.t.unregister(self.arena)
            self.arena = torch.empty(m.total, dtype=torch.uint8, device=self.device,
                                     pin_memory=self.pin)
            # The NIC writes outside any stream: kernels queued on the
            # memory's previous user (caching allocator) must be done first.
            _stream_sync(self.arena)
            self.t.register(self.arena)
        offs = list(range(0, m.total, self.chunk))
        self._via_ipc = False
        stale = False
        failures, bad, sources = 0, set(), []
        src = None
        i = 0
        try:
            while i < len(offs):
                if src is None:
                    src = self.reg.assign(version=version, member=self.member, exclude=sorted(bad))
                    if src is None:
                        raise RuntimeError(f"no source holds version {version}")
                    sources.append(src["member"])
                    if self._ipc_usable(src) and self._read_ipc(src, offs[i], m.total):
                        self._via_ipc = True
                        i = len(offs)
                        break
                rolling = hasattr(self.t, "read_window")
                ops = [(src["addr"] + off, off, min(self.chunk, m.total - off))
                       for off in (offs[i:] if rolling else offs[i:i + self.window])]
                try:
                    if rolling:     # keep `window` chunks in flight, no gap between batches
                        self.t.read_window(src["url"], ops, self.arena, self.window)
                    else:
                        self.t.read_batch(src["url"], ops, self.arena)
                    i += len(ops)
                except TransferError as e:
                    if rolling:
                        i += getattr(e, "done", 0)
                    failures += 1
                    log.warning("%s: read of v%d from %s failed (%s); switching source",
                                self.member, version, src["member"], e)
                    self.reg.report_failure(version=version, source=src["member"],
                                            reporter=self.member)
                    stale |= self._release(version, src["member"])
                    if src["member"] != PUBLISHER:
                        bad.add(src["member"])
                    src = None
                    if failures > self.max_fail:
                        raise
        except BaseException:
            # give back the assignment we still hold (e.g. too many failures)
            if src is not None:
                try:
                    self._release(version, src["member"])
                except Exception:  # noqa: BLE001
                    pass
            raise
        if src is not None:
            stale |= self._release(version, src["member"])
        return stale, failures, sources

    _via_ipc = False

    def _ipc_usable(self, src):
        if not (CUDA_IPC and src.get("ipc") and self.arena is not None and self.arena.is_cuda):
            return False
        if src["member"] in self._no_ipc:
            return False
        from connex.cudaipc import _ipc_ok_cached

        return _ipc_ok_cached(self.t.url, src["url"])

    _no_ipc: set = frozenset()

    def _read_ipc(self, src, start, end):
        """Copy bytes [start, end) of ``src``'s arena over CUDA IPC. False on
        any failure (the caller reads the same source over RDMA instead)."""
        from connex.cudaipc import open_handle

        dev = self.arena.device
        remote = None
        try:
            remote = open_handle(src["ipc"], dev)
            if remote.numel() < end:
                raise ValueError(f"source arena has {remote.numel()} bytes, need {end}")
            stream = torch.cuda.Stream(dev)
            # the arena's previous users (caching allocator) come first
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                self.arena[start:end].copy_(remote[start:end], non_blocking=True)
            stream.synchronize()
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("%s: CUDA IPC read from %s failed (%s); reading it over RDMA",
                        self.member, src["member"], e)
            self._no_ipc = set(self._no_ipc) | {src["member"]}
            return False
        finally:
            del remote     # closes the mapping once torch drops its last reference

    def tensors(self):
        return unpack(self.arena, self.manifest)

    def commit(self, version):
        """Mark ``version`` applied and offer it to other pullers (unless
        this member does not relay: then its arena is freed)."""
        self.version = version
        if self.relay:
            done = dict(version=version, member=self.member, url=self.t.url,
                        addr=self.arena.data_ptr())
            ipc = self.ipc.export(self.arena)
            if ipc is not None:
                done["ipc"] = ipc
            self.reg.done(**done)
            return
        self.reg.done(version=version, member=self.member, url=self.t.url, addr=0, hold=False)
        self.t.unregister(self.arena)
        self.arena = None
        self.manifest = None

    def sync(self, apply, version=None):
        """pull + apply(iterable of (name, tensor)) + commit. Returns stats."""
        m = self.pull(version)
        t0 = time.perf_counter()
        apply(self.tensors())
        _stream_sync(self.arena)
        self.stats["apply_s"] = time.perf_counter() - t0
        self.commit(m.version)
        return self.stats

    def close(self, leave=True):
        self._stop.set()
        if leave:
            try:
                self.reg.leave(member=self.member)
            except Exception:
                pass
