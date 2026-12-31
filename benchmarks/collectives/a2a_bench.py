# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""All-to-all benchmark (issue #43): native connex-rs collective vs a naive
per-peer path vs torch.distributed (NCCL on GPUs, gloo on CPU).

    torchrun --nproc-per-node 4 benchmarks/collectives/a2a_bench.py --out DIR
    torchrun --nproc-per-node 2 benchmarks/collectives/a2a_bench.py --cpu --out DIR   # host dry run

Rows per size, per path:
  native   one connex_rs all_to_all per rank (one engine command)
  naive    one 2-member group per peer and one all_to_all_v call per peer
           from Python (same engine, same transport): isolates batching
  torch    dist.all_to_all_single (NCCL on GPU)
and, with --ragged, the MoE form with uneven counts:
  native-v counts exchanged inside the native collective
  torch-v  counts all_to_all_single first, then the payload

Size convention (as nccl-tests alltoall): `bytes` is the total a rank sends,
split evenly over all ranks (self included). algbw = bytes / time,
busbw = algbw * (n-1)/n. Times are host wall clock per iteration, each
iteration ends when the output is usable (torch rows include a
torch.cuda.synchronize, native rows end at Work.wait()). Latency reported
is the max over ranks of each rank's percentile. Correctness: the first
iteration of every size and path is checked against an oracle (each
element encodes source, destination and index); a failed check marks the
row BAD and the run exits nonzero.
"""

import argparse
import json
import os
import resource
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from connex.collectives import create_group  # noqa: E402


def ip_addr():
    """$CONNEX_ADVERTISE_IP, else the first InfiniBand IPv4 address, else
    the host name's address, else loopback (connex.rl.transport)."""
    from connex.rl.transport import advertise_ip
    return advertise_ip()


def oracle(src, dst, rows, dev):
    # int32 elements: src in bits 24.., dst in bits 16..23, index low 16 bits
    return (torch.arange(rows, dtype=torch.int32, device=dev) & 0xFFFF) | (src << 24) | (dst << 16)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]


def ragged_counts(n, rows, it, seed):
    g = torch.Generator().manual_seed(seed * 1000 + it)
    w = torch.rand(n, n, generator=g) + 0.2
    w = (w / w.sum(1, keepdim=True) * rows * n).floor().long()
    return w  # w[src][dst] rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true", help="host tensors, gloo baseline")
    ap.add_argument("--min-bytes", type=int, default=1 << 10)
    ap.add_argument("--max-bytes", type=int, default=256 << 20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--paths", default="native,naive,torch")
    ap.add_argument("--ragged", action="store_true")
    ap.add_argument("--timeout-ms", type=int, default=60000)
    a = ap.parse_args()

    rank = int(os.environ["RANK"])
    n = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    if a.cpu:
        dev = torch.device("cpu")
        dist.init_process_group("gloo")
    else:
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
        dist.init_process_group("nccl", device_id=dev)
        torch.empty(1, device=dev)  # create the context before the engine starts
    cpu_pg = dist.new_group(backend="gloo")

    import connex_rs
    from connex.pd.dataplane import setup_ucx_env

    ip = ip_addr()
    setup_ucx_env(ip)
    eng = connex_rs.Engine("a2a-bench", rank, listen_ip=ip, advertise_ip=ip)
    urls = [None] * n
    dist.all_gather_object(urls, eng.local_url, group=cpu_pg)
    g = create_group(urls, eng, timeout_ms=a.timeout_ms)
    pairs = {}
    for j in range(n):
        if j != rank:
            pairs[j] = create_group([urls[rank], urls[j]], eng, timeout_ms=a.timeout_ms)
    # Ranks are by logical id: with stage = torch rank they agree.
    assert g.rank == rank, (g.rank, rank)
    # Warm every link (connection setup out of the timed region).
    t = torch.zeros(n, dtype=torch.int32, device=dev)
    g.all_to_all(torch.zeros_like(t), t)
    one = torch.zeros(1, dtype=torch.int32, device=dev)
    ws = []
    for j, pg in sorted(pairs.items()):
        c = [0, 0]
        c[1 - pg.rank] = 1
        ws.append(pg.all_to_all_v(torch.zeros_like(one), one, c, recv_counts=c, async_op=True))
    for w in ws:
        w.wait()
    dist.barrier(group=cpu_pg)

    paths = a.paths.split(",")
    if a.ragged:
        paths = [p + "-v" if p in ("native", "torch") else p for p in paths if p != "naive"]
    os.makedirs(a.out, exist_ok=True)
    rows_out = []
    bad = 0
    size = a.min_bytes
    while size <= a.max_bytes:
        rows = max(1, size // 4 // n)  # int32 rows per destination
        for path in paths:
            if a.ragged:
                W = ragged_counts(n, rows, 0, size)
                sc = W[rank].tolist()
                rc = W[:, rank].tolist()
            else:
                sc = [rows] * n
                rc = [rows] * n
            inp = torch.cat([oracle(rank, j, sc[j], dev) for j in range(n)])
            out = torch.full((sum(rc) + 16,), -1, dtype=torch.int32, device=dev)
            want = torch.cat([oracle(j, rank, rc[j], dev) for j in range(n)])
            times = []
            cpu0 = resource.getrusage(resource.RUSAGE_SELF)
            st0 = eng.stats()
            ok = True
            for it in range(a.warmup + a.iters):
                if not a.cpu:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                if path == "native":
                    g.all_to_all_v(out, inp, sc, recv_counts=rc)
                elif path == "native-v":
                    g.all_to_all_v(out, inp, sc)
                elif path == "naive":
                    ws = []
                    for j in sorted(pairs, key=lambda j: (j - rank) % n):
                        pg = pairs[j]
                        other = 1 - pg.rank
                        s2 = [0, 0]
                        r2 = [0, 0]
                        s2[other] = sc[j]
                        r2[other] = rc[j]
                        o = sum(sc[:j])
                        ro = sum(rc[:j])
                        # The pair group's own slice is empty; the payload
                        # for peer j sits at rows o.. of inp.
                        ws.append(pg.all_to_all_v(out.narrow(0, ro, rc[j]),
                                                  inp.narrow(0, o, sc[j]),
                                                  s2, recv_counts=r2, async_op=True))
                    for w in ws:
                        w.wait()
                    so = sum(sc[:rank])
                    ro = sum(rc[:rank])
                    out.narrow(0, ro, sc[rank]).copy_(inp.narrow(0, so, sc[rank]))
                    if not a.cpu:
                        torch.cuda.synchronize()
                elif path == "torch":
                    dist.all_to_all_single(out[:sum(rc)], inp, rc, sc)
                    if not a.cpu:
                        torch.cuda.synchronize()
                elif path == "torch-v":
                    cnt = torch.tensor(sc, dtype=torch.int64, device=dev)
                    rcnt = torch.empty_like(cnt)
                    dist.all_to_all_single(rcnt, cnt)
                    rcl = rcnt.tolist()
                    dist.all_to_all_single(out[:sum(rcl)], inp, rcl, sc)
                    if not a.cpu:
                        torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if it == 0:
                    ok = torch.equal(out[:sum(rc)], want) and bool((out[sum(rc):] == -1).all())
                    out.fill_(-1)
                if it >= a.warmup:
                    times.append(dt)
            cpu1 = resource.getrusage(resource.RUSAGE_SELF)
            st1 = eng.stats()
            cpu_us = ((cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)) \
                / (a.warmup + a.iters) * 1e6
            mine = {"p50": pct(times, 50), "p95": pct(times, 95), "p99": pct(times, 99),
                    "ok": ok, "cpu_us": cpu_us,
                    "cmds": (st1["colls"] - st0["colls"]) / (a.warmup + a.iters)}
            allr = [None] * n
            dist.all_gather_object(allr, mine, group=cpu_pg)
            if rank == 0:
                sent = sum(sc) * 4
                p50 = max(x["p50"] for x in allr)
                algbw = sent / p50 / 1e9
                row = {"bytes": sent, "path": path, "world": n,
                       "p50_us": p50 * 1e6, "p95_us": max(x["p95"] for x in allr) * 1e6,
                       "p99_us": max(x["p99"] for x in allr) * 1e6,
                       "algbw_GBps": algbw, "busbw_GBps": algbw * (n - 1) / n,
                       "cpu_us_per_iter": max(x["cpu_us"] for x in allr),
                       "native_cmds_per_iter": allr[0]["cmds"],
                       "ok": all(x["ok"] for x in allr)}
                rows_out.append(row)
                bad += 0 if row["ok"] else 1
                print(f"{sent:>12} {path:>9} p50 {row['p50_us']:10.1f} us  p99 {row['p99_us']:10.1f} us"
                      f"  busbw {row['busbw_GBps']:7.2f} GB/s  cpu {row['cpu_us_per_iter']:8.1f} us"
                      f"  cmds {row['native_cmds_per_iter']:.1f}  {'ok' if row['ok'] else 'BAD'}",
                      flush=True)
            dist.barrier(group=cpu_pg)
        size *= 4
    if rank == 0:
        meta = {"torch": torch.__version__, "cuda": torch.version.cuda,
                "nccl": ".".join(map(str, torch.cuda.nccl.version())) if not a.cpu else None,
                "connex_rs": getattr(connex_rs, "__version__", None),
                "ucx_tls": os.environ.get("UCX_TLS"), "world": n, "cpu": a.cpu,
                "ragged": a.ragged, "iters": a.iters, "warmup": a.warmup,
                "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if not a.cpu else []}
        name = "a2a_ragged.json" if a.ragged else "a2a.json"
        with open(os.path.join(a.out, name), "w") as f:
            json.dump({"meta": meta, "rows": rows_out}, f, indent=1)
    eng_stats = eng.stats()
    dist.barrier(group=cpu_pg)
    eng.close()
    dist.destroy_process_group()
    if rank == 0:
        print(f"coll_failures {eng_stats['coll_failures']}  bad rows {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
