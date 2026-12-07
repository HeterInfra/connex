# SPDX-License-Identifier: Apache-2.0
"""connex.rl same-host CUDA IPC path: when it is chosen, that it carries the
source's handle through the registry, and that every failure falls back to
the RDMA read of the same source (CPU; the copy itself is checked on GPUs)."""
import torch

from connex.rl import LocalTransport, WeightPublisher, WeightRegistry, WeightSubscriber
from connex.rl import sync as S


def named(v):
    g = torch.Generator().manual_seed(v)
    return [("a", torch.randn(1000, generator=g)), ("b", torch.randn(7, 3, generator=g).half())]


def check(sub, v):
    for (n1, t1), (n2, t2) in zip(named(v), sub.tensors()):
        assert n1 == n2 and torch.equal(t1, t2)


def _setup(chunk=512):
    reg = WeightRegistry(fanout=2)
    pub = WeightPublisher(reg, LocalTransport("trainer"))
    sub = WeightSubscriber(reg, LocalTransport("e0"), "e0", chunk_bytes=chunk, heartbeat_s=0)
    return reg, pub, sub


def test_registry_passes_ipc_through_to_readers():
    reg = WeightRegistry()
    reg.publish(version=1, manifest={}, url="t", addr=1, ipc={"share": [1]})
    assert reg.assign(version=1, member="e0")["ipc"] == {"share": [1]}
    reg.done(version=1, member="e0", url="u", addr=2, ipc={"share": [2]})
    reg.publish(version=2, manifest={}, url="t", addr=1)          # no handle
    assert reg.assign(version=2, member="e1")["ipc"] is None


def test_cpu_arena_publishes_no_handle_and_works_with_an_old_registry():
    calls = []

    class OldRegistry(WeightRegistry):          # signature before the ipc field
        def publish(self, version, manifest, url, addr):
            calls.append(addr)
            return super().publish(version, manifest, url, addr)

    reg = OldRegistry()
    WeightPublisher(reg, LocalTransport("t")).publish(named(1))
    assert calls


def test_ipc_path_used_when_usable(monkeypatch):
    reg, pub, sub = _setup()
    v = pub.publish(named(1))
    src_arena = pub.arenas[0][0]
    copied = []

    def fake_ipc(self, src, start, end, up=None, prog=None):
        self.arena[start:end].copy_(src_arena[start:end])
        copied.append((src["member"], start, end))
        return end

    monkeypatch.setattr(S.WeightSubscriber, "_ipc_usable", lambda self, src: True)
    monkeypatch.setattr(S.WeightSubscriber, "_read_ipc", fake_ipc)
    sub.sync(lambda it: None)
    check(sub, v)
    assert copied == [("trainer", 0, pub.manifest.total)]
    assert sub.t.reads == 0 and sub.stats["cuda_ipc"] is True


def test_ipc_failure_falls_back_to_rdma_of_the_same_source(monkeypatch):
    reg, pub, sub = _setup()
    v = pub.publish(named(1))
    monkeypatch.setattr(S.WeightSubscriber, "_ipc_usable", lambda self, src: True)
    monkeypatch.setattr(S.WeightSubscriber, "_read_ipc", lambda self, src, a, b, up=None, prog=None: a)
    sub.sync(lambda it: None)
    check(sub, v)
    assert sub.t.reads > 0 and sub.stats["cuda_ipc"] is False
    assert sub.stats["sources"] == ["trainer"] and sub.stats["source_failures"] == 0


def test_ipc_failure_midway_continues_over_rdma_from_there(monkeypatch):
    reg, pub, sub = _setup()
    v = pub.publish(named(1))
    src_arena = pub.arenas[0][0]
    half = sub.chunk

    def half_ipc(self, src, start, end, up=None, prog=None):
        self.arena[start:half].copy_(src_arena[start:half])
        return half

    monkeypatch.setattr(S.WeightSubscriber, "_ipc_usable", lambda self, src: True)
    monkeypatch.setattr(S.WeightSubscriber, "_read_ipc", half_ipc)
    sub.sync(lambda it: None)
    check(sub, v)
    total = pub.manifest.total
    assert sub.t.reads == len(range(half, total, sub.chunk))
    assert sub.stats["cuda_ipc"] is False


def test_open_failure_is_caught_and_remembered(monkeypatch):
    import connex.cudaipc as C

    reg, pub, sub = _setup()
    pub.publish(named(1))
    sub.arena = torch.empty(16, dtype=torch.uint8)

    def boom(info, device):
        raise RuntimeError("invalid resource handle")

    monkeypatch.setattr(C, "open_handle", boom)
    assert sub._read_ipc({"member": "trainer", "ipc": {"share": []}}, 0, 16) == 0
    assert "trainer" in sub._no_ipc


def test_ipc_usable_rules(monkeypatch):
    reg, pub, sub = _setup()
    src = {"member": "trainer", "url": "local://trainer", "ipc": {"share": []}}
    sub.arena = torch.empty(16, dtype=torch.uint8)
    assert not sub._ipc_usable(src)                     # host arena: RDMA
    assert not sub._ipc_usable({**src, "ipc": None})    # source without a handle
    monkeypatch.setattr(S, "CUDA_IPC", False)
    assert not sub._ipc_usable(src)


def test_cpu_member_does_not_touch_cuda(monkeypatch):
    seen = []
    import connex.cudaipc as C

    monkeypatch.setattr(C, "publish_gpu", lambda url, dev: seen.append(dev))
    S._IpcExports("u").identity(torch.device("cpu"))
    assert seen == []
    assert S._IpcExports("u").export(torch.empty(4)) is None
