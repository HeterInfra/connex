# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""connex.collectives on host tensors: several connex-rs engines in one
process (threads), TCP loopback. Skipped without a connex_rs that has
collectives."""

import os
import threading

import pytest

torch = pytest.importorskip("torch")
connex_rs = pytest.importorskip("connex_rs")
if not hasattr(connex_rs.Engine, "group"):
    pytest.skip("connex_rs without collectives", allow_module_level=True)

from connex.collectives import CollectiveError, create_group  # noqa: E402

os.environ.setdefault("UCX_TLS", "tcp")
os.environ.setdefault("UCX_WARN_UNUSED_ENV_VARS", "n")


def world(name, n):
    engines = [connex_rs.Engine(name, i, listen_ip="127.0.0.1") for i in range(n)]
    urls = [e.local_url for e in engines]
    return [create_group(urls, e) for e in engines]


def run_all(groups, fn):
    out = [None] * len(groups)

    def go(i):
        try:
            out[i] = fn(groups[i])
        except BaseException as e:  # noqa: BLE001
            out[i] = e

    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(groups))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return out


def counts(src, dst, it):
    return [0, 1, 3, 17, 250][(src * 3 + dst + it) % 5]


def payload(src, dst, it, rows, cols):
    base = src * 100000 + dst * 1000 + it * 10
    return (torch.arange(rows * cols, dtype=torch.int64) + base).reshape(rows, cols)


@pytest.mark.parametrize("n", [2, 4])
def test_all_to_all_v_matches_oracle(n):
    groups = world(f"cxa2a{n}", n)
    cols = 6

    def fn(g):
        r = g.rank
        res = []
        for it in range(4):
            sc = [counts(r, j, it) for j in range(n)]
            inp = torch.cat([payload(r, j, it, sc[j], cols) for j in range(n)])
            rc = [counts(j, r, it) for j in range(n)]
            out = torch.full((sum(rc) + 3, cols), -1, dtype=torch.int64)
            w = g.all_to_all_v(out, inp, sc, recv_counts=rc if it % 2 else None, async_op=True)
            w.wait()
            want = torch.cat([payload(j, r, it, rc[j], cols) for j in range(n)])
            res.append((w.recv_counts == rc, torch.equal(out[:sum(rc)], want),
                        bool((out[sum(rc):] == -1).all())))
        return res

    for r, res in enumerate(run_all(groups, fn)):
        assert not isinstance(res, BaseException), res
        assert all(all(x) for x in res), (r, res)
    for g in groups:
        assert g.engine.stats()["colls"] == 4
        g.engine.close()


def test_all_to_all_equal_and_errors():
    groups = world("cxa2aeq", 3)

    def fn(g):
        r = g.rank
        inp = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4) + 100 * r
        out = torch.zeros_like(inp)
        g.all_to_all(out, inp)
        want = torch.stack([torch.arange(4, dtype=torch.float32) + 4 * r + 100 * j for j in range(3)])
        ok = torch.equal(out, want)
        # Mismatch: rank 0 expects 1 row from rank 1, which sends 2.
        sc = [2, 2, 2]
        rc = [2, 1 if r == 0 else 2, 2]
        inp2 = torch.ones(6, 4)
        out2 = torch.zeros(6, 4)
        try:
            g.all_to_all_v(out2, inp2, sc, recv_counts=rc, timeout_ms=3000)
            err = None
        except CollectiveError as e:
            err = str(e)
        return ok, err, g.broken

    res = run_all(groups, fn)
    assert all(not isinstance(x, BaseException) for x in res), res
    assert all(x[0] for x in res)
    assert res[0][1] and "size mismatch" in res[0][1] and res[0][2]
    with pytest.raises(CollectiveError, match="broken"):
        groups[0].all_to_all(torch.zeros(3, 1), torch.zeros(3, 1))
    with pytest.raises(ValueError):
        groups[1].all_to_all_v(torch.zeros(3, 1), torch.zeros(3, 2), [1, 1, 1])
    for g in groups:
        g.engine.close()
