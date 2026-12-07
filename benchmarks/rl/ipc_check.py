# SPDX-License-Identifier: Apache-2.0
"""Correctness of same-host weight pulls (CUDA IPC or RDMA): one trainer and
N receivers on one host, one GPU each. The trainer publishes ``--versions``
versions of random bf16 tensors; every receiver pulls each one and compares
the SHA-256 of its arena with the trainer's. Prints one JSON line per
(receiver, version) and exits non-zero on any mismatch.

  python ipc_check.py --gpus 0,1,2                  # CUDA IPC where possible
  CONNEX_RL_CUDA_IPC=0 python ipc_check.py --gpus 0,1,2   # RDMA only
"""
import argparse
import hashlib
import json
import sys

import torch
import torch.multiprocessing as mp


def _sha(t):
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


def trainer(reg_url, dev, versions, mb, q_go, q_sha):
    from connex.rl import RegistryClient, WeightPublisher, make_transport
    torch.cuda.set_device(dev)
    pub = WeightPublisher(RegistryClient(reg_url), make_transport("connex-rs", lid=("ipcchk", 0, 0, 0)),
                          device="cuda")
    for v in range(1, versions + 1):
        q_go.get()
        g = torch.Generator(device="cuda").manual_seed(v)
        named = [(f"w{i}", torch.randn(mb << 19, generator=g, device="cuda", dtype=torch.bfloat16))
                 for i in range(4)]
        pub.publish(named, version=v)
        slot = [a for a, ver in pub.arenas if ver == v][0]
        q_sha.put((v, _sha(slot[:pub.manifest.total])))
    q_go.get()


def receiver(reg_url, idx, dev, versions, q_res):
    from connex.rl import RegistryClient, WeightSubscriber, make_transport
    torch.cuda.set_device(dev)
    reg = RegistryClient(reg_url)
    sub = WeightSubscriber(reg, make_transport("connex-rs", lid=("ipcchk", 1, 0, idx)), f"rx{idx}",
                           device="cuda", heartbeat_s=0)
    for v in range(1, versions + 1):
        reg.get_latest(wait_newer_than=v - 1, timeout=600)
        st = sub.sync(lambda it: None, version=v)
        q_res.put({"idx": idx, "version": st["version"], "sha": _sha(sub.arena[:sub.manifest.total]),
                   "pull_s": st["pull_s"], "cuda_ipc": st.get("cuda_ipc"),
                   "sources": st["sources"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2", help="first = trainer")
    ap.add_argument("--versions", type=int, default=3)
    ap.add_argument("--mb", type=int, default=64, help="MB per tensor (4 tensors)")
    a = ap.parse_args()
    from connex.rl import RegistryServer, WeightRegistry
    gpus = [int(x) for x in a.gpus.split(",")]
    ctx = mp.get_context("spawn")
    srv = RegistryServer(WeightRegistry(fanout=2))
    url = f"http://127.0.0.1:{srv.port}"
    q_go, q_sha, q_res = ctx.Queue(), ctx.Queue(), ctx.Queue()
    tr = ctx.Process(target=trainer, args=(url, gpus[0], a.versions, a.mb, q_go, q_sha))
    rx = [ctx.Process(target=receiver, args=(url, i, g, a.versions, q_res))
          for i, g in enumerate(gpus[1:])]
    for p in [tr, *rx]:
        p.start()
    bad = 0
    for v in range(1, a.versions + 1):
        q_go.put("go")
        ver, want = q_sha.get(timeout=600)
        for _ in rx:
            r = q_res.get(timeout=600)
            r["ok"] = r["sha"] == want and r["version"] == ver
            bad += not r["ok"]
            print(json.dumps(r), flush=True)
    q_go.put("stop")
    for p in [tr, *rx]:
        p.join(timeout=60)
    srv.close()
    print(json.dumps({"mismatches": bad}), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
