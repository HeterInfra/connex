# SPDX-License-Identifier: Apache-2.0
"""connex.rl chunk relay: readers that start together form a chain behind
the trainer, each reading chunks its upstream already holds (CPU)."""
import threading
import time

import pytest
import torch

from connex.rl import LocalTransport, WeightPublisher, WeightRegistry, WeightSubscriber
from connex.rl import sync as S
from connex.rl.registry import PUBLISHER
from connex.rl.transport import TransferError


def named(v, n=4000):
    g = torch.Generator().manual_seed(v)
    return [("a", torch.randn(n, generator=g)), ("b", torch.randn(7, 3, generator=g).half())]


def check(sub, v, n=4000):
    for (n1, t1), (n2, t2) in zip(named(v, n), sub.tensors()):
        assert n1 == n2 and torch.equal(t1, t2)


class SlowTransport(LocalTransport):
    """Each chunk read takes ``delay`` s; reads block while ``hold`` is clear."""

    def __init__(self, name, delay=0.002, hold=None):
        super().__init__(name)
        self.delay = delay
        self.hold = hold
        self.served = 0

    def read(self, remote_url, remote_addr, dst, dst_off, length, timeout_ms=None):
        if self.hold is not None and not self.hold.wait(10):
            raise TransferError("held")
        time.sleep(self.delay)
        super().read(remote_url, remote_addr, dst, dst_off, length, timeout_ms)


# -- registry ------------------------------------------------------------------
def _reg_with_v1(chain=True):
    reg = WeightRegistry(fanout=2, chain=chain)
    reg.publish(1, {}, "local://t", 0)
    for m in ("a", "b", "c"):
        reg.join(m, f"local://{m}")
    return reg


def test_second_reader_chains_behind_a_partial_holder():
    reg = _reg_with_v1()
    assert reg.begin(1, "a", "local://a", 10)["ok"]
    assert reg.assign(1, "a")["member"] == PUBLISHER
    assert reg.begin(1, "b", "local://b", 20)["ok"]
    s = reg.assign(1, "b")
    assert s["member"] == "a" and s["partial"] is True
    reg.begin(1, "c", "local://c", 30)
    assert reg.assign(1, "c")["member"] == "b"      # a serves one reader: chain, not tree


def test_no_cycle_when_both_begin_before_either_is_assigned():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    reg.begin(1, "b", "local://b", 20)
    assert reg.assign(1, "a")["member"] == PUBLISHER  # nobody reads the trainer yet
    assert reg.assign(1, "b")["member"] == "a"
    # a loses its source and asks again: b is free but reads from a, so not b
    reg.release(1, PUBLISHER, member="a")
    assert reg.assign(1, "a", exclude=[PUBLISHER]) is None


def test_a_full_peer_with_spare_fanout_beats_a_partial_holder():
    reg = _reg_with_v1()
    reg.done(1, "a", "local://a", 10)
    reg.begin(1, "b", "local://b", 20)
    assert reg.assign(1, "c")["member"] == "a"


def test_wait_progress_and_gone():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    assert reg.wait_progress(1, "a", 0, timeout=0.05) == {"upto": 0}
    reg.progress(1, "a", 128)
    assert reg.wait_progress(1, "a", 0, timeout=0.05) == {"upto": 128}
    reg.done(1, "a", "local://a", 10)
    assert reg.wait_progress(1, "a", 128, timeout=0.05) == {"upto": None}
    reg.leave("a")
    assert reg.wait_progress(1, "a", 128, timeout=0.05) == {"gone": True}


def test_restart_marks_downstream_reads_stale():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    reg.assign(1, "a")                              # a reads the trainer
    assert reg.assign(1, "b")["member"] == "a"      # b reads a's partial copy
    reg.begin(1, "a", "local://a", 10)              # a starts over (its read was stale)
    assert reg.release(1, "a", member="b").get("stale") is True


def test_done_keeps_the_readers_of_a_partial_copy():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    reg.assign(1, "a")
    assert reg.assign(1, "b")["member"] == "a"
    reg.done(1, "a", "local://a", 10)
    assert reg.status()["holders"]["1"]["a"] == 1
    reg.release(1, "a", member="b")
    assert reg.status()["holders"]["1"]["a"] == 0


def test_chain_off_keeps_the_tree():
    reg = _reg_with_v1(chain=False)
    assert reg.begin(1, "a", "local://a", 10)["ok"] is False
    assert reg.assign(1, "a")["member"] == PUBLISHER
    assert reg.assign(1, "b")["member"] == PUBLISHER


# -- subscribers ---------------------------------------------------------------
def _sync_all(subs):
    errs, stats = [], {}

    def run(s):
        try:
            stats[s.member] = s.sync(lambda it: None)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=run, args=(s,)) for s in subs]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errs, errs
    return stats


def test_readers_starting_together_form_a_chain_and_get_the_right_bytes():
    reg = WeightRegistry(fanout=2)
    tt = SlowTransport("trainer")
    pub = WeightPublisher(reg, tt)
    subs = [WeightSubscriber(reg, SlowTransport(f"e{i}"), f"e{i}", chunk_bytes=1024,
                             heartbeat_s=0) for i in range(3)]
    v = pub.publish(named(1))
    stats = _sync_all(subs)
    for s in subs:
        check(s, v)
    # one reader reads the trainer, the others read a receiver still filling
    firsts = sorted(st["sources"][0] for st in stats.values())
    assert firsts.count(PUBLISHER) == 1, stats
    assert sum(st["chained"] for st in stats.values()) == 2


def test_upstream_dies_midway_downstream_finishes_from_the_trainer():
    reg = WeightRegistry(fanout=2)
    pub = WeightPublisher(reg, LocalTransport("trainer"))
    hold = threading.Event()
    a = WeightSubscriber(reg, SlowTransport("a", hold=hold), "a", chunk_bytes=1024, heartbeat_s=0)
    b = WeightSubscriber(reg, SlowTransport("b"), "b", chunk_bytes=1024, heartbeat_s=0)
    v = pub.publish(named(1))
    total = pub.manifest.total
    # a starts and gets 3 chunks, then stalls
    a_arena_ready = threading.Event()
    reads = {"n": 0}
    orig = a.t.read

    def counted(*args, **kw):
        reads["n"] += 1
        if reads["n"] > 3:
            a_arena_ready.set()
            raise TransferError("a dies")
        hold.set()
        return orig(*args, **kw)

    a.t.read = counted
    a.max_fail = 0
    ta = threading.Thread(target=lambda: pytest.raises(Exception, a.sync, lambda it: None))
    b_started = threading.Event()

    def run_b():
        b_started.set()
        b.sync(lambda it: None)

    # make sure b chains behind a: a must have begun first
    ta.start()
    for _ in range(200):
        if "a" in reg.holders.get(v, {}):
            break
        time.sleep(0.005)
    tb = threading.Thread(target=run_b)
    tb.start()
    a_arena_ready.wait(5)
    a.t.kill()
    ta.join(10)
    tb.join(20)
    check(b, v)
    assert b.stats["sources"][0] in ("a", PUBLISHER)
    assert b.stats["sources"][-1] == PUBLISHER
    assert total > 3 * 1024


def test_old_registry_without_begin_still_works():
    class Old:
        def __init__(self, reg):
            self.reg = reg

        def __getattr__(self, n):
            if n in ("begin", "progress", "wait_progress"):
                raise AttributeError(n)
            return getattr(self.reg, n)

    reg = WeightRegistry(fanout=2)
    pub = WeightPublisher(reg, LocalTransport("trainer"))
    sub = WeightSubscriber(Old(reg), LocalTransport("e0"), "e0", chunk_bytes=1024, heartbeat_s=0)
    v = pub.publish(named(1))
    sub.sync(lambda it: None)
    check(sub, v)
    assert sub.stats["chained"] is False


def test_upstream_stall_raises():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    up = S._Upstream(reg, 1, "a", stall_s=0.3)
    try:
        assert up.has(64, block=False) is False
        time.sleep(0.4)
        with pytest.raises(TransferError):
            up.has(64, block=True)
    finally:
        up.close()


def test_no_relay_member_does_not_register_as_partial():
    reg = WeightRegistry(fanout=2)
    pub = WeightPublisher(reg, LocalTransport("trainer"))
    sub = WeightSubscriber(reg, LocalTransport("e0"), "e0", chunk_bytes=1024, heartbeat_s=0,
                           relay=False)
    v = pub.publish(named(1))
    got = []
    sub.sync(lambda it: got.extend((n, t.clone()) for n, t in it))
    assert all(n1 == n2 and torch.equal(t1, t2) for (n1, t1), (n2, t2) in zip(named(v), got))
    assert "e0" not in reg.holders[v]


# -- locality ------------------------------------------------------------------
def _topo_reg():
    # trainer on socket 0 next to g0; g2, g3 on socket 1
    P = {"t": ["h", "r0", "sw0", "t"], "g0": ["h", "r0", "sw0", "g0"],
         "g2": ["h", "r1", "sw1", "g2"], "g3": ["h", "r1", "sw1", "g3"]}
    reg = WeightRegistry(fanout=2)
    reg.publish(1, {}, "local://t", 0, place=P["t"])
    return reg, P


def test_far_reader_leaves_the_trainer_to_a_nearer_one():
    reg, P = _topo_reg()
    for m in ("g2", "g0", "g3"):
        reg.begin(1, m, f"local://{m}", 1, place=P[m])
    # g2 (other socket) does not take the idle trainer: g3 on its own switch
    assert reg.assign(1, "g2", place=P["g2"])["member"] == "g3"
    assert reg.assign(1, "g0", place=P["g0"])["member"] == PUBLISHER
    # g3: g2 reads from it, so the free g0 next to the trainer -> one crossing
    assert reg.assign(1, "g3", place=P["g3"])["member"] == "g0"


def test_reader_prefers_a_partial_on_its_own_switch_over_the_far_trainer():
    reg, P = _topo_reg()
    reg.begin(1, "g3", "local://g3", 1, place=P["g3"])
    reg.begin(1, "g2", "local://g2", 1, place=P["g2"])
    assert reg.assign(1, "g3", place=P["g3"])["member"] == "g2"
    assert reg.assign(1, "g2", place=P["g2"])["member"] == PUBLISHER  # g3 is behind it


def test_no_place_keeps_arrival_order():
    reg = _reg_with_v1()
    reg.begin(1, "a", "local://a", 10)
    reg.begin(1, "b", "local://b", 20)
    assert reg.assign(1, "b")["member"] == PUBLISHER
    assert reg.assign(1, "a")["member"] == "b"
