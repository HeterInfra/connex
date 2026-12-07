# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""Same-host CUDA IPC between Connex endpoints.

Shared by pipeline parallelism (connex.adapters.vllm.pp) and RL weight sync
(connex.rl). An endpoint publishes its GPU identity in a file under
``CONNEX_PP_GPU_DIR`` (default /dev/shm, which same-host CUDA IPC already
needs to share); ``ipc_ok`` says whether two endpoints can open each other's
memory. ``export_handle`` / ``open_handle`` carry one CUDA allocation across
processes in a JSON-safe form.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time

import torch

log = logging.getLogger("connex.cudaipc")


_GPU_DIR = os.getenv("CONNEX_PP_GPU_DIR", "/dev/shm")


def _gpu_file(url: str) -> str:
    host_port = url.split("#", 1)[0]
    return os.path.join(_GPU_DIR, "cxppgpu-" + "".join(c if c.isalnum() else "_" for c in host_port))


def publish_gpu(url: str, device: torch.device) -> None:
    """Write this endpoint's GPU UUID and the GPUs it can see, for ipc_ok().
    Same-host CUDA IPC already needs a /dev/shm shared by both processes
    (ipcchan's flags live there), so peers that can use IPC can read it."""
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        own = str(torch.cuda.get_device_properties(idx).uuid)
        n = torch.cuda.device_count()
        seen = [str(torch.cuda.get_device_properties(i).uuid) for i in range(n)]
        # GPUs whose memory a kernel on ours can address (the IPC ring of a
        # peer on another GPU is read over peer-to-peer access)
        p2p = [seen[i] for i in range(n)
               if i == idx or torch.cuda.can_device_access_peer(idx, i)]
        path = _gpu_file(url)
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"gpu": own, "visible": seen, "p2p": p2p}, f)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001 - no file: peers fall back to RDMA
        log.debug("cudaipc: cannot publish GPU identity for %s: %s", url, e)


def _gpu_info(url: str):
    try:
        with open(_gpu_file(url)) as f:
            d = json.load(f)
        return d["gpu"], set(d["visible"]), set(d.get("p2p", [d["gpu"]]))
    except Exception:  # noqa: BLE001
        return None


def ipc_ok(a: str, b: str) -> bool:
    """Whether endpoints ``a`` and ``b`` can exchange CUDA IPC handles: same
    host (IP) and each can see the other's GPU. Stages in separate containers
    that each see only their own GPU share the IP but cannot open each
    other's handles (issue #40), and two GPUs without peer-to-peer access
    cannot read each other's rings. Symmetric, so both ends and every TP rank
    decide the same; without the published identities (older peer, separate
    /dev/shm) the answer is no and the stages use the RDMA path."""
    if not (a and b) or a.split(":", 1)[0] != b.split(":", 1)[0]:
        return False
    ia, ib = _gpu_info(a), _gpu_info(b)
    if ia is None or ib is None:
        return False
    # each sees the other's GPU, and each GPU can address the other's memory
    return ia[0] in ib[1] and ib[0] in ia[1] and ia[0] in ib[2] and ib[0] in ia[2]


_IPC_CACHE: dict = {}
_IPC_TTL_S = 5.0


def _ipc_ok_cached(a: str, b: str) -> bool:
    """ipc_ok() without reading two files on every step."""
    now = time.monotonic()
    hit = _IPC_CACHE.get((a, b))
    if hit is not None and now - hit[1] < _IPC_TTL_S:
        return hit[0]
    ok = ipc_ok(a, b)
    if _gpu_info(a) is None or _gpu_info(b) is None:
        return ok   # a peer not up yet: decide again next time, do not cache
    if len(_IPC_CACHE) > 256:
        _IPC_CACHE.clear()
    _IPC_CACHE[(a, b)] = (ok, now)
    return ok


def _enc(x):
    if isinstance(x, (bytes, bytearray)):
        return {"b64": base64.b64encode(bytes(x)).decode()}
    return x


def _dec(x):
    if isinstance(x, dict) and "b64" in x:
        return base64.b64decode(x["b64"])
    return x


def export_handle(t: torch.Tensor) -> dict | None:
    """A JSON-safe description of ``t``'s CUDA memory that another process on
    the same host can open with ``open_handle``; None when ``t`` is not
    shareable (CPU memory, or the export fails). ``t`` must start at its
    storage's first byte and stay alive while readers may open it."""
    if not t.is_cuda or t.storage_offset() != 0:
        return None
    try:
        share = t.untyped_storage()._share_cuda_()
    except Exception as e:  # noqa: BLE001
        log.debug("cudaipc: cannot export %s bytes: %s", t.numel(), e)
        return None
    try:
        gpu = str(torch.cuda.get_device_properties(t.device.index).uuid)
    except Exception:  # noqa: BLE001
        gpu = None
    return {"share": [_enc(x) for x in share], "nbytes": t.numel() * t.element_size(),
            "gpu": gpu, "pid": os.getpid()}


def open_handle(info: dict, device: torch.device) -> torch.Tensor:
    """Open ``export_handle``'s ``info`` as a uint8 tensor on ``device``'s
    context (the memory may live on a peer GPU, read over peer access).
    Dropping the last reference closes the mapping. Raises on failure."""
    args = [_dec(x) for x in info["share"]]
    args[0] = device.index if device.index is not None else torch.cuda.current_device()
    storage = torch.UntypedStorage._new_shared_cuda(*args)
    t = torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (storage.nbytes(),))
    return t[:int(info["nbytes"])]


def gpu_place(device) -> list:
    """Where ``device`` sits in the host's PCIe tree: the sysfs path of its
    PCI function split into components (root complex, bridges/switch ports,
    device). Two GPUs share a longer prefix the closer they are (same PCIe
    switch > same root complex/socket > other socket). [] if unknown."""
    try:
        if device is None or getattr(device, "type", None) != "cuda":
            return []
        idx = device.index if device.index is not None else torch.cuda.current_device()
        p = torch.cuda.get_device_properties(idx)
        bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        path = os.path.realpath(f"/sys/bus/pci/devices/{bdf}")
        comps = [c for c in path.split("/") if c.startswith("pci") or c.count(":") == 2]
        return comps if comps and comps[-1] == bdf else []
    except Exception:  # noqa: BLE001
        return []


def closeness(a, b) -> int:
    """Length of the common prefix of two places (see ``gpu_place``; the
    first component is the host)."""
    if not a or not b:
        return 0
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
