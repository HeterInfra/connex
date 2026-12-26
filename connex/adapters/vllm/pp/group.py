# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""``--pp-group-cls connex.adapters.vllm.pp.group.ConnexPPGroup``

A vLLM ``GroupCoordinator`` for the pipeline-parallel group whose
inter-stage traffic goes over connex-rs (UCX; GPUDirect RDMA where the NIC
allows) instead of NCCL:

* ``isend_tensor_dict`` / ``irecv_tensor_dict``: the hidden states and
  residual passed from stage to stage;
* ``sibling_broadcast`` (and ``make_sibling_device_group`` on older vLLM): the V2 model
  runner's broadcast of the sampled tokens from the last stage to the other
  stages (received asynchronously, see :mod:`hostwait`).

Two modes:

* **in-process** (stock vLLM PP: all stages are ranks of one
  torch.distributed world, ``--pipeline-parallel-size N``): every rank opens
  a link and the links exchange URLs over the group's CPU (gloo) group.
  Nothing else changes; this is the drop-in "PP without NCCL" mode.
* **external** (``--pipeline-stage-rank k``: each stage is its own vLLM
  instance, driven by :mod:`connex.adapters.vllm.pp.executor`): the group
  reports stage k of N; the peers of each step come from the step's route,
  which the executor attaches to the SchedulerOutput and the worker
  (:mod:`connex.adapters.vllm.pp.worker`) hands to :meth:`begin_step`.
  With TP > 1 every TP rank is an endpoint and exchanges the hidden states
  with the same TP rank of the neighbour stage (the stage reports one URL per
  rank); TP rank 0 receives the sampled tokens and shares them over the TP
  group.

Between hosts the receiver owns the buffers and the sender's NIC writes
them, flag after data (:mod:`rdmachan`), so like the same-host CUDA IPC path
(:mod:`ipcchan`) no Python thread of either side releases a stream wait.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any

import torch

from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group

from connex.adapters.vllm.pp.link import StageLink
from connex.adapters.vllm.pp.trace import tr

log = logging.getLogger("vllm.connex_pp")

MODEL_ID = os.getenv("CONNEX_PP_MODEL_ID", "cxpp")
# Between hosts, for messages that do not come over a push channel (the
# first ones from a new sender, or with CONNEX_PP_RDMA_PUSH=0): let streams
# wait for data that a Python thread releases instead of waiting on the CPU
# (faster, but a CUDA call that holds the GIL and waits for the device, e.g.
# a first kernel load, can deadlock against it).
XHOST_STREAM_WAIT = os.getenv("CONNEX_PP_XHOST_STREAM_WAIT", "0") == "1"
# Sampled tokens across hosts go over a receiver-owned push channel (one per
# sender) from the PUSH_MARGIN-th step of an (epoch, sender) on; before that
# (the receiver tells the sender the boundary on the first step) they come
# the slow way, filled on the CPU.
PUSH_MARGIN = int(os.getenv("CONNEX_PP_PUSH_MARGIN", "8"))
_SAMPLED_SLOTS = 64
_SAMPLED_SLOT = 1 << 16
# A sampled-token receive released by a host thread (XHOST_STREAM_WAIT) whose
# bytes have not come in this long stops the process instead of leaving the
# stream (and every later receive queued behind it) waiting forever.
SAMPLED_WAIT_S = float(os.getenv("CONNEX_PP_SAMPLED_TIMEOUT_S", "60"))
# Inbox items of the current epoch older than this many steps are dropped.
_INBOX_HORIZON = 4096
# One stage per instance with TP > 1: every TP rank is a pipeline endpoint
# and exchanges the hidden states with the same TP rank of the neighbour
# stage (the route lists one URL per rank, ";"-separated). Off: TP rank 0
# receives and broadcasts to the other ranks over the TP group.
TP_ENDPOINTS = os.getenv("CONNEX_PP_TP_ENDPOINTS", "1") == "1"


def _sibling_device_group(coord, group_desc: str | None = None):
    """A second device communicator with ``coord``'s membership, for
    collectives that run beside the ones on ``coord.device_group``.
    Collective over the whole world. vLLM before the PP broadcast group
    (#72636) provides ``make_sibling_device_group``; newer vLLM does not, so
    the ranks of every group are gathered and one group is made per set."""
    make = getattr(coord, "make_sibling_device_group", None)
    if make is not None:
        return make(group_desc)
    world = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(world, list(coord.ranks))
    backend = torch.distributed.get_backend(coord.device_group)
    sibling = None
    for ranks in sorted({tuple(r) for r in world}):
        pg = torch.distributed.new_group(list(ranks), backend=backend,
                                         group_desc=group_desc)
        if coord.rank in ranks:
            sibling = pg
    assert sibling is not None
    return sibling


class ConnexPPGroup(GroupCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        # for placeholder tensors of steps without upstream data
        self._max_batched = vllm_config.scheduler_config.max_num_batched_tokens
        model_config = vllm_config.model_config
        self._hidden = model_config.get_hidden_size() if model_config else 0
        self._dtype = model_config.dtype if model_config else torch.bfloat16
        # Ring for the steps in flight: (pp + 1) steps of hidden states +
        # residual at the largest batch.
        elem = torch.empty(0, dtype=self._dtype).element_size()
        step_bytes = self._max_batched * max(self._hidden, 1) * 2 * elem
        step_bytes = max(step_bytes, int(os.getenv("CONNEX_PP_IPC_SLOT_MB", "0")) << 20)
        ring_mb = int(os.getenv("CONNEX_PP_RING_MB", "0")) or max(
            64, -(-(parallel_config.pipeline_parallel_size + 1) * step_bytes // (1 << 20)))
        log.info("connex-pp: ring %d MiB per direction (%s; step %.1f MiB = %d tokens x "
                 "hidden %d x 2 x %d B)", ring_mb,
                 "CONNEX_PP_RING_MB" if os.getenv("CONNEX_PP_RING_MB") else "from engine config",
                 step_bytes / (1 << 20), self._max_batched, self._hidden, elem)
        self.stage_rank = getattr(parallel_config, "pipeline_stage_rank", None)
        self.external = self.stage_rank is not None
        self.tp = get_tp_group()
        self.tp_rank = self.tp.rank_in_group
        self.tp_size = self.tp.world_size
        self._step_key: tuple = (0, 0)
        self._send_count = 0
        self._recv_count = 0
        self._bcast_idx = 0
        self._route: list[str] = []
        self._last_shapes: dict[str, tuple] | None = None
        self._tp_sibling = None
        # In-process mode with CONNEX_PP_SAMPLED_NCCL=1: sampled tokens go
        # over vLLM's own broadcast group instead of the link.
        self._sampled_nccl = (not self.external
                              and os.getenv("CONNEX_PP_SAMPLED_NCCL") == "1")
        self._waiter = None
        self._pending_slots: dict[tuple, int] = {}
        self._deferred: deque = deque()
        self._staging: _PinnedStaging | None = None
        self._slow_logged = False
        self._step_count = 0
        self._push_first: dict[tuple, int] = {}   # (sender url, epoch) -> first key
        self._push_pending: deque = deque()       # keys whose receive waits on a push
        self._route_peers: tuple | None = None    # (route, spares) last seen
        self._warm_thread = None
        self._local_step = self.stage_rank is not None
        # While set (warmup), receives wait on the CPU instead of queueing a
        # stream wait: a stream wait that only a Python thread of this
        # process can release deadlocks against CUDA calls that hold the GIL
        # and synchronize the device, such as a first kernel (module) load,
        # and warmup is where the kernels load.
        self.blocking = False
        self.link: StageLink | None = None
        self.timing = {"send_s": 0.0, "recv_wait_s": 0.0, "steps": 0}

        if self.external:
            num_stages = parallel_config.pipeline_parallel_size
            # Stage k of N; the other stages are not ranks of this world.
            self.rank_in_group = self.stage_rank
            self.world_size = num_stages
            self.ranks = [self.rank if i == self.stage_rank else -1 - i
                          for i in range(num_stages)]
            # TP rank 0 handles the sampled tokens (and, without per-rank
            # endpoints, the hidden states) for the whole stage.
            self.is_endpoint = self.tp_rank == 0
            replica = int(os.getenv("CONNEX_PP_REPLICA", "0"))
            # CONNEX_PP_DATA_PORT is TP rank 0's data port; rank r listens on
            # the next ones (ports.py: no overlap with other stages/replicas).
            from connex.adapters.vllm.pp.ports import rank_port

            port = rank_port(int(os.getenv("CONNEX_PP_DATA_PORT", "0")), self.tp_rank)
            if self.is_endpoint or (TP_ENDPOINTS and self.tp_size > 1):
                middle = 0 < self.stage_rank < num_stages - 1
                self.link = StageLink(MODEL_ID, self.stage_rank, self.tp_rank, replica, self.device,
                                      port=port, ring_mb=ring_mb, ipc_slot_bytes=step_bytes,
                                      ipc_slots=max(3, parallel_config.pipeline_parallel_size + 1),
                                      sampled_slots=_SAMPLED_SLOTS,
                                      sampled_slot_bytes=_SAMPLED_SLOT,
                                      chan_rings=2 if middle else 1)
                self.link.abort_callbacks.append(self._on_abort)
            log.info("Connex PP group: stage %d of %d, TP rank %d%s", self.stage_rank,
                     num_stages, self.tp_rank,
                     f", endpoint {self.link.url}" if self.link else "")
            if self.tp_size > 1:
                # TP rank 0 receives the sampled tokens from the last stage
                # and shares them over a side communicator of the TP group
                # (made here: newer vLLM no longer asks the PP group for one).
                self._tp_sibling = _sibling_device_group(self.tp, "connex_pp_sampled")
        else:
            # In-process PP: one link per rank, URLs exchanged over gloo.
            self.is_endpoint = True
            if self.world_size > 1:
                middle = 0 < self.rank_in_group < self.world_size - 1
                self.link = StageLink(MODEL_ID, self.rank_in_group, self.tp_rank, 0,
                                      self.device, ring_mb=ring_mb, ipc_slot_bytes=step_bytes,
                                      ipc_slots=max(3, self.world_size + 1),
                                      sampled_slots=_SAMPLED_SLOTS,
                                      sampled_slot_bytes=_SAMPLED_SLOT,
                                      chan_rings=2 if middle else 1)
                urls: list[Any] = [None] * self.world_size
                torch.distributed.all_gather_object(urls, self.link.url, group=self.cpu_group)
                self._route = list(urls)
                # One connection per pair, opened by the lower rank (two
                # simultaneous connects would replace each other).
                for i, url in enumerate(urls):
                    if i > self.rank_in_group:
                        self.link.connect(url)
                for i in range(self.world_size):
                    if i != self.rank_in_group:
                        peer = (MODEL_ID, i, self.tp_rank, 0)
                        if not self.link.wait_up(peer):
                            raise RuntimeError(f"connex-pp: no link to PP rank {i}")
                torch.distributed.barrier(group=self.cpu_group)
                log.info("Connex PP group (in-process): rank %d of %d at %s",
                         self.rank_in_group, self.world_size, self.link.url)

    # ------------------------------------------------------------- per step
    def begin_step(self, meta: dict | None) -> None:
        """External mode: the step's (epoch, seq) and the data URLs of the
        stages on its route (set by the worker before execute_model)."""
        if meta is None:
            # A step that did not come from the pipeline (warmup / dummy run
            # of this stage alone): no inter-stage traffic.
            self._local_step = self.external
            return
        # A step completed as lost (after a failover, before the scheduler
        # recomputed its requests) only runs locally: nothing is sent and
        # nobody will send to it.
        self._local_step = bool(meta.get("doomed"))
        epoch, seq, route = meta["epoch"], meta["seq"], meta["route"]
        if self.link is not None and epoch > self.link.min_epoch:
            self.link.abort(epoch)
        self._step_key = (epoch, seq)
        tr("w_begin", seq)
        self._route = route
        self._bcast_idx = 0
        self._max_tokens = meta.get("max_tokens", 1)
        if self.link is not None:
            spares = meta.get("spares") or {}
            peers = (tuple(route), tuple(sorted((k, tuple(v)) for k, v in spares.items())))
            if peers != self._route_peers:
                self._route_peers = peers
                self._route_changed(route, spares)
            if seq % 256 == 0:
                self.link.prune_inbox(epoch, seq - _INBOX_HORIZON)

    def _route_changed(self, route: list, spares: dict) -> None:
        """The route or its spares changed: retire our channels to peers that
        are neither (#3: they would hold ring space and polls), and warm the
        hops a spare would take over (connection, keys, the push channels),
        so a failover does not pay for them on its first steps."""
        from connex.adapters.vllm.pp.link import _peer_id

        def eps(entry):
            if not entry:
                return []
            per_rank = self._per_rank(entry)
            if per_rank:
                return [self._rank_url(entry, True)]
            return [self._rank_url(entry)] if self.is_endpoint else []

        keep = set()
        for e in route:
            for u in eps(e):
                keep.add(_peer_id(u))
        for lst in spares.values():
            for e in lst:
                for u in eps(e):
                    keep.add(_peer_id(u))
        try:
            self.link.retain_tx(keep)
            self.link.retain_rx(keep)
        except Exception:  # noqa: BLE001
            log.exception("connex-pp: retiring channels failed")
        if not spares or os.getenv("CONNEX_PP_WARM_SPARES", "1") != "1":
            return
        me, last = self.rank_in_group, self.world_size - 1
        todo = []
        for st, lst in spares.items():
            st = int(st)
            for e in lst:
                if not e or self._same_host(e.split(";")[0]):
                    continue   # same host: CUDA IPC, nothing to warm
                for u in eps(e):
                    if st == me + 1:
                        todo.append(("want", u, "h"))      # we would send it hidden states
                    elif st == me - 1:
                        todo.append(("announce", u, "h"))  # it would send us hidden states
                    if self.is_endpoint and u == self._rank_url(e):
                        if st == last and me != last:
                            todo.append(("announce", u, "s"))  # its sampled tokens to us
                        elif me == last and st != last:
                            todo.append(("want", u, "s"))      # ours to it
        if not todo:
            return
        import threading

        def warm(todo=todo, link=self.link, dev=self.device):
            torch.cuda.set_device(dev)
            for what, u, tag in todo:
                try:
                    if what == "want":
                        link.want_chan(u, tag)
                    else:
                        link.connect(u)
                        link.announce(_peer_id(u), tag)
                except Exception as e:  # noqa: BLE001
                    log.warning("connex-pp: warming the hop to spare %s failed: %s", u, e)
            log.info("connex-pp: warmed %d hop(s) to spares", len(todo))

        self._warm_thread = threading.Thread(target=warm, name="cx-pp-warm", daemon=True)
        self._warm_thread.start()

    # Keys are (epoch, seq, idx): idx -1 for the hidden states of a step,
    # 0.. for the sampled-token broadcasts within it.
    def _key(self, sending: bool) -> tuple:
        if self.external:
            return (*self._step_key, -1)
        # In-process: the k-th send of a rank pairs with the k-th receive of
        # its successor.
        if sending:
            self._send_count += 1
            return (0, self._send_count, -1)
        self._recv_count += 1
        return (0, self._recv_count, -1)

    def _on_abort(self, epoch: int) -> None:
        # Let every stream that still waits for sampled tokens of an older
        # epoch go (the requests are recomputed, the bytes are not used).
        if self.link is not None:
            # same-host sampled-token channels are per epoch
            self.link.close_chans(lambda k: k[1][0] == "s" and k[1][1] < epoch)
            # Runs on the link's receive thread (an ABORT message) while the
            # step thread appends to these: iterate snapshots (list() of a
            # deque or dict is atomic under the GIL, a generator is not).
            pending = list(self._push_pending)
            for key in pending:
                if key[0] < epoch:
                    self.link.forget_push(key)
            self._push_pending = deque(k for k in pending if k[0] >= epoch)
        for k in [k for k in list(self._push_first) if k[1] < epoch]:
            self._push_first.pop(k, None)
        if self._waiter is None:
            return
        for key in [k for k in list(self._pending_slots) if k[0] < epoch]:
            slot = self._pending_slots.pop(key, None)
            if slot is not None:
                self._waiter.release(slot)

    # --------------------------------------------------- inter-stage tensors
    def isend_tensor_dict(self, tensor_dict, dst=None, all_gather_group=None,
                          all_gather_tensors=None):
        if self.world_size <= 1:
            return []
        if self._local_step:
            return []
        key = self._key(sending=True)
        rank = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        url = self._route[rank] if self._route else None
        per_rank = self._per_rank(url)
        if not (self.is_endpoint or per_rank):
            return []
        tensors = {k: v for k, v in tensor_dict.items() if isinstance(v, torch.Tensor)}
        meta = {k: v for k, v in tensor_dict.items() if not isinstance(v, torch.Tensor)}
        t0 = time.perf_counter()
        self.link.send_tensors(self._rank_url(url, per_rank), key, tensors, meta or None)
        self.timing["send_s"] += time.perf_counter() - t0
        tr("w_sent", key[1])
        return []

    def send_tensor_dict(self, tensor_dict, dst=None, all_gather_group=None,
                         all_gather_tensors=None):
        self.isend_tensor_dict(tensor_dict, dst, all_gather_group, all_gather_tensors)
        return None

    def irecv_tensor_dict(self, src=None, all_gather_group=None, all_gather_tensors=None):
        if self.world_size <= 1:
            return None, [], []
        if self._local_step:
            return self._aborted_dict(), [], []
        key = self._key(sending=False)
        td = None
        src = self._route[(self.rank_in_group - 1) % self.world_size] if self._route else None
        per_rank = self._per_rank(src)
        if self.is_endpoint or per_rank:
            t0 = time.perf_counter()
            # Messages whose bytes come through a Python thread (one-sided
            # reads from another host, before the sender has our push
            # channel) are waited for on the CPU, not with a stream wait (see
            # _defer_sampled for why a Python-released stream wait is unsafe).
            # Pushed and same-host messages are released by the sender.
            blocking = self.blocking or not (self._same_host(src) or XHOST_STREAM_WAIT)
            tr("w_recv", key[1])
            got = self.link.recv_tensors(key, blocking=blocking)
            tr("w_recv_ret", key[1])
            self.timing["recv_wait_s"] += time.perf_counter() - t0
            self.timing["steps"] += 1
            if got is None:
                td = self._aborted_dict()
            else:
                tensors, meta = got
                td = dict(tensors)
                if meta:
                    td.update(meta)
                self._last_shapes = {k: (v.shape[1:], v.dtype) for k, v in tensors.items()}
        if self.external and self.tp_size > 1 and not per_rank:
            td = self.tp.broadcast_tensor_dict(td, src=0)
        return td, [], []

    def _per_rank(self, peer: str | None) -> bool:
        """Hidden states to/from ``peer`` go TP rank to TP rank: both this
        stage and the peer list one endpoint per TP rank (the same answer
        on both sides and on every rank)."""
        if not (self.external and self.tp_size > 1 and peer and self._route):
            return False
        own = self._route[self.rank_in_group] if len(self._route) > self.rank_in_group else None
        return bool(own) and (len(peer.split(";")) == self.tp_size
                              and len(own.split(";")) == self.tp_size)

    def _rank_url(self, url: str | None, per_rank: bool = False) -> str | None:
        """The endpoint of ``url`` (a route entry) this rank talks to."""
        if not url:
            return url
        parts = url.split(";")
        return parts[self.tp_rank] if per_rank else parts[0]

    def recv_tensor_dict(self, src=None, all_gather_group=None, all_gather_tensors=None):
        return self.irecv_tensor_dict(src, all_gather_group, all_gather_tensors)[0]

    def _aborted_dict(self) -> dict:
        """Zeros of the expected shapes for a step whose upstream is gone
        or that has none (warmup): its values are never used."""
        n = getattr(self, "_max_tokens", None) or self._max_batched
        shapes = self._last_shapes or {"hidden_states": ((self._hidden,), self._dtype),
                                       "residual": ((self._hidden,), self._dtype)}
        return {k: torch.zeros((n, *s), dtype=dt, device=self.device)
                for k, (s, dt) in shapes.items()}

    # ------------------------------------------- sampled-token broadcast (V2)
    def make_sibling_device_group(self, group_desc: str | None = None):
        # Only vLLM before #72636 calls this; newer vLLM passes its PP
        # broadcast group to sibling_broadcast instead.
        if self._sampled_nccl:
            return super().make_sibling_device_group(group_desc)
        return None

    def sibling_broadcast(self, tensor: torch.Tensor, src: int, group) -> None:
        if self._sampled_nccl:
            return super().sibling_broadcast(tensor, src, group)
        if self._local_step:
            return  # the receiver keeps whatever the tensor holds
        if self.is_last_rank:
            self._send_sampled(tensor)
        else:
            self._recv_sampled(tensor)

    def _bkey(self) -> tuple:
        if self.external:
            k = (*self._step_key, self._bcast_idx)
            self._bcast_idx += 1
            return k
        self._bcast_idx += 1
        return (0, self._bcast_idx, 0)

    def _send_sampled(self, tensor: torch.Tensor) -> None:
        key = self._bkey()
        tr("w_send_sampled", self._step_key[1] if self.external else key[1])
        if not self.is_endpoint:
            return
        stream = torch.cuda.current_stream(self.device)
        if all(u and self.link.same_host(u) for u in self._route[:self.world_size - 1]):
            for url in [self._rank_url(u) for u in self._route[:self.world_size - 1]]:
                self._push_sampled(url, key[0], tensor)
            return
        num = self.world_size - 1
        peers = [self._rank_url(u) for u in self._route[:num]]
        staged: list = []

        def payload(staged=staged):
            return staged[0].numpy().tobytes()

        def slow(url):
            if not staged:
                host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
                host.copy_(tensor, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
                staged.extend((host, ev))
            self.link.send_bytes(url, key, payload, event=staged[1])

        from connex.adapters.vllm.pp.link import _peer_id

        for url in peers:
            if not url:
                continue   # no live replica on the route (failover in progress)
            if self.link.same_host(url):
                self._push_sampled(url, key[0], tensor)
                continue
            # The receiver's channel carries this key when it told us so for
            # this epoch (extra = (epoch, first seq)).
            tx = self.link._tx_chans.get((_peer_id(url), ("p", "s")))
            ex = getattr(tx, "extra", None)
            if (tx is not None and not tx.dead and ex is not None and key[0] == ex[0]
                    and key[1] >= ex[1] and key[2] < 4):
                if self.link.push_sampled(tx, url, key,
                                          [tensor.contiguous().view(-1).view(torch.uint8)]):
                    continue
            slow(url)

    _SAMPLED_SLOT = _SAMPLED_SLOT

    def _push_sampled(self, url: str, epoch: int, tensor: torch.Tensor) -> None:
        ch, new = self.link.tx_chan(url, ("s", epoch), self._SAMPLED_SLOT, 16)
        if new:
            self.link.send_bytes(url, (epoch, -1, -2), ("chan", ch.info))
        ch.push([tensor.contiguous().view(-1).view(torch.uint8)])

    def _same_host(self, url: str | None) -> bool:
        """Same decision on every TP rank (only TP rank 0 has a link)."""
        from connex.adapters.vllm.pp.link import IPC_ENABLED

        from connex.adapters.vllm.pp.link import _ipc_ok_cached

        own = self._route[self.rank_in_group] if len(self._route) > self.rank_in_group else None
        return bool(IPC_ENABLED and url and own and url.split(":", 1)[0] == own.split(":", 1)[0]
                    and _ipc_ok_cached(own, url))

    def _recv_sampled(self, tensor: torch.Tensor) -> None:
        key = self._bkey()
        tr("w_recv_sampled", self._step_key[1] if self.external else key[1])
        src = self._rank_url(self._route[self.world_size - 1]) if self._route else None
        if self._same_host(src):
            if self.is_endpoint:
                self._pop_sampled(src, key[0], tensor)
            if self.external and self.tp_size > 1:
                torch.distributed.broadcast(tensor, src=self.tp.ranks[0],
                                            group=self._tp_sibling)
        elif self.blocking:
            if self.is_endpoint:
                data = self.link.take(key)
                if data is not None:
                    tensor.view(-1).view(torch.uint8).copy_(
                        torch.frombuffer(bytearray(data), dtype=torch.uint8))
            if self.external and self.tp_size > 1:
                torch.distributed.broadcast(tensor, src=self.tp.ranks[0],
                                            group=self._tp_sibling)
        elif self._push_ok(src, key):
            if self.is_endpoint:
                self._pull_pushed(src, key, tensor)
            if self.external and self.tp_size > 1:
                torch.distributed.broadcast(tensor, src=self.tp.ranks[0],
                                            group=self._tp_sibling)
        elif XHOST_STREAM_WAIT:
            if self.is_endpoint:
                if self._waiter is None:
                    from connex.adapters.vllm.pp.hostwait import HostFlagWaiter

                    self._waiter = HostFlagWaiter(self.device)
                slot = self._waiter.post(tensor)
                self._pending_slots[key] = slot
                self._watch(key, slot)
            if self.external and self.tp_size > 1:
                torch.distributed.broadcast(tensor, src=self.tp.ranks[0],
                                            group=self._tp_sibling)
        else:
            if not self._slow_logged and self.is_endpoint:
                from connex.adapters.vllm.pp.link import push_supported

                if not push_supported():
                    self._slow_logged = True
                    log.info("connex-pp: sampled tokens from another host are received "
                             "on the CPU every step (no push channel: connex-rs without "
                             "Engine.put_chain cancel support, or CONNEX_PP_RDMA_PUSH=0)")
            self._defer_sampled(key, tensor)

    def _push_ok(self, src: str | None, key: tuple) -> bool:
        """Whether this cross-host receive waits on the push channel. The
        same answer on every TP rank (it depends only on the route and the
        keys): from the PUSH_MARGIN-th step of an (epoch, sender) on."""
        from connex.adapters.vllm.pp.link import push_supported

        if not (src and push_supported()) or key[2] >= 4:
            return False
        first = self._push_first.setdefault((src, key[0]), key[1])
        if first == key[1] and self.is_endpoint and self.link is not None:
            from connex.adapters.vllm.pp.link import _peer_id

            # Tell the sender now; it pushes from first + margin on. One
            # channel per sender: a new one only when there is none yet (a
            # spare's was announced ahead, see _route_changed).
            frm = (key[0], first + PUSH_MARGIN)
            ch = self.link._rx_chans.get((_peer_id(src), ("p", "s")))
            if ch is None or ch.retired:
                self.link.push_rx(_peer_id(src), "s", announce=frm)
            else:
                self.link.update_chan(ch, frm)
        return key[1] >= first + PUSH_MARGIN

    def _pull_pushed(self, src: str, key: tuple, tensor: torch.Tensor) -> None:
        from connex.adapters.vllm.pp.link import _peer_id

        ch = self.link._rx_chans.get((_peer_id(src), ("p", "s")))
        n = tensor.numel() * tensor.element_size()
        if ch is None or ch.retired:
            # No channel (the sender failed and its epoch is being aborted,
            # or ours was given up): the sender sends the slow way. Take it on
            # the CPU; never leave the tensor as it is.
            data = self.link.take(key, timeout=60.0)
            if data is None:
                if key[0] < self.link.min_epoch:
                    return   # aborted: the step is recomputed
                raise RuntimeError(f"connex-pp: sampled tokens {key} from {src} never came")
            tensor.view(-1).view(torch.uint8).copy_(
                torch.frombuffer(bytearray(data), dtype=torch.uint8)[:n])
            return
        v = key[1] * 4 + key[2]
        ch.skip_to(v)
        buf = ch.wait(v, key[0])
        # If the sender sends this one the slow way after all (it got the
        # boundary late, or its push failed), the rx thread fills the slot.
        self.link.expect_push(key, ch, v)
        self._push_pending.append(key)
        while len(self._push_pending) > 4 * _SAMPLED_SLOTS:
            self.link.forget_push(self._push_pending.popleft())
        tensor.view(-1).view(torch.uint8).copy_(buf[:n], non_blocking=True)
        ch.done(v)

    def _defer_sampled(self, key: tuple, tensor: torch.Tensor) -> None:
        """From another host: queue nothing on the GPU now. The tensor is
        consumed pp steps later; before_step() fills it on the CPU just before
        that step. A stream wait released by one of our Python threads would
        deadlock against a CUDA call that holds the GIL and waits for the
        device (a first Triton kernel load does), and a new replica loads
        kernels in its first steps: that hung a cross-host failover."""
        self._deferred.append((self._step_count, key, tensor))

    def before_step(self) -> None:
        """Called at the start of every execute_model (ConnexPPWorker):
        complete the sampled-token receives this step consumes."""
        self._step_count += 1
        depth = self.world_size
        while self._deferred and self._deferred[0][0] <= self._step_count - depth:
            _, key, tensor = self._deferred.popleft()
            if self.is_endpoint:
                data = self.link.take(key, timeout=60.0)
                if data is not None:
                    # A blocking copy from pageable memory would wait for all
                    # the work queued on the stream (the steps in flight),
                    # every step. Copy from reused pinned memory instead,
                    # ordered on the stream like the work that reads it.
                    if self._staging is None:
                        self._staging = _PinnedStaging()
                    self._staging.copy(tensor.view(-1).view(torch.uint8), data,
                                       torch.cuda.current_stream(self.device))
                elif key[0] >= self.link.min_epoch:
                    # not aborted, just never came: do not decode on garbage
                    raise RuntimeError(f"connex-pp: sampled tokens {key} never came")
            if self.external and self.tp_size > 1:
                self.tp.broadcast(tensor, src=0)

    def _pop_sampled(self, src: str, epoch: int, tensor: torch.Tensor) -> None:
        """Same host: the last stage's GPU writes the tokens into its ring and
        sets the flag; our stream waits for it and copies (no Python on the
        path, see ipcchan.py). The channel is announced once per epoch."""
        from connex.adapters.vllm.pp.link import _peer_id

        peer = _peer_id(src)
        ch = self.link._rx_chans.get((peer, ("s", epoch)))
        if ch is None:
            msg = self.link.take((epoch, -1, -2), timeout=30.0)
            if msg is None:
                if epoch < self.link.min_epoch:
                    return   # epoch aborted: the requests are recomputed
                # The sender never announced its channel: reading on would
                # use garbage tokens and leave ch.i one behind the sender.
                raise RuntimeError(f"connex-pp: no sampled-token channel from {src} for "
                                   f"epoch {epoch}")
            ch = self.link.rx_chan(peer, ("s", epoch), msg[1])
        i = ch.i
        ch.i += 1
        buf = ch.wait(i)
        n = tensor.numel() * tensor.element_size()
        tensor.view(-1).view(torch.uint8).copy_(buf[:n])
        ch.done(i)

    def _watch(self, key: tuple, slot: int) -> None:
        """Fill ``slot`` when the bytes for ``key`` arrive (a waiter thread)."""
        _SampledFiller.get(self).add(key, slot)

    def destroy(self):
        if self.link is not None:
            self.link.close()
        super().destroy()


class _SampledFiller:
    """One thread per group that moves arriving sampled-token payloads into
    the waiter's staging slots, in the order the receives were posted."""

    _inst: dict[int, "_SampledFiller"] = {}

    @classmethod
    def get(cls, group: ConnexPPGroup) -> "_SampledFiller":
        inst = cls._inst.get(id(group))
        if inst is None:
            inst = cls._inst[id(group)] = cls(group)
        return inst

    def __init__(self, group: ConnexPPGroup):
        import queue
        import threading

        self.group = group
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, name="cx-pp-sampled", daemon=True).start()

    def add(self, key: tuple, slot: int) -> None:
        self.q.put((key, slot))

    def _loop(self) -> None:
        g = self.group
        while True:
            key, slot = self.q.get()
            # None once the key's epoch is aborted, or on timeout
            data = g.link.take(key, timeout=SAMPLED_WAIT_S)
            if g._pending_slots.get(key) != slot:
                continue  # already released by an abort
            if data is None and key[0] >= g.link.min_epoch and not g.link._closed:
                # Lost for a live step: the stream must not go on with the
                # tensor as it is, and the receives queued behind this one
                # must not wait forever.
                g.link.fatal(f"sampled tokens {key} did not arrive in {SAMPLED_WAIT_S:.0f} s")
            g._pending_slots.pop(key, None)
            g._waiter.fill(slot, data)


class _PinnedStaging:
    """Pinned host buffers, reused, for the host-to-device copies of the
    sampled tokens received on the CPU. A buffer is written again only once
    the copy that last read it has run (its event)."""

    MAX_BUFS = 8

    def __init__(self):
        self.bufs: list[list] = []   # [host uint8 tensor, event of its last copy]
        self.next = 0

    def _alloc(self, n: int) -> torch.Tensor:
        return torch.empty(n, dtype=torch.uint8, pin_memory=True)

    def _event(self, stream):
        ev = torch.cuda.Event()
        ev.record(stream)
        return ev

    def _pick(self, n: int) -> list:
        for b in self.bufs:
            if b[0].numel() >= n and (b[1] is None or b[1].query()):
                return b
        if len(self.bufs) < self.MAX_BUFS:
            b = [self._alloc(max(n, 4096)), None]
            self.bufs.append(b)
            return b
        # All in flight: wait for the oldest one's copy.
        b = self.bufs[self.next]
        self.next = (self.next + 1) % len(self.bufs)
        if b[1] is not None:
            b[1].synchronize()
            b[1] = None
        if b[0].numel() < n:
            b[0] = self._alloc(n)
        return b

    def copy(self, dst: torch.Tensor, data, stream) -> None:
        """Queue on ``stream`` a copy of the bytes ``data`` into ``dst`` (a
        uint8 view of the same length)."""
        import numpy as np

        src = np.frombuffer(data, dtype=np.uint8)
        b = self._pick(src.size)
        host = b[0][:src.size]
        host.numpy()[:] = src
        dst.copy_(host, non_blocking=True)
        b[1] = self._event(stream)
