# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Connex project
"""Native fixed-membership collectives on connex-rs (issue #43, P0).

A group is an immutable list of connex-rs engine URLs. Ranks are the sort
order of the members' logical ids, the same on every member. Each
collective is one native command per rank: the connex-rs progress thread
posts every per-peer transfer itself (UCX tagged messages from the tensor
memory, zero-copy over CUDA IPC or RDMA where UCX supports it). NCCL is not
used on this path.

    import connex_rs
    from connex.collectives import create_group

    eng = connex_rs.Engine("moe", rank, listen_ip=ip)
    # ... publish eng.local_url, collect every member's URL ...
    group = create_group(urls, eng)
    work = group.all_to_all_v(out, inp, send_counts, async_op=True)
    work.wait()
    work.recv_counts   # rows received from each rank

Counts are rows along dim 0 (like ``torch.distributed.all_to_all_single``
split sizes). Every member must issue the same collectives in the same
order. A failed collective (peer failure, timeout, size mismatch) raises
``CollectiveError`` and breaks the group; create a new group to continue.

Streams (P0): before submission the caller's current CUDA stream is waited
for on the host up to that point (a CUDA event, not a device-wide
synchronize); ``Work.wait()`` returns when the data has landed, then copies
this rank's own slice on the current stream. Tensors must stay alive and
unmodified until ``wait()`` returns; ``Work`` keeps references to them.
"""

from __future__ import annotations


class CollectiveError(RuntimeError):
    """A collective failed; its group is broken."""


def _rows(t):
    if t.dim() == 0:
        raise ValueError("collective tensors need at least one dimension")
    if not t.is_contiguous():
        raise ValueError("collective tensors must be contiguous")


def _row_bytes(t):
    n = 1
    for d in t.shape[1:]:
        n *= d
    return n * t.element_size()


class Work:
    """Handle of one collective."""

    def __init__(self, group, native, out, inp, row_bytes, self_copy):
        self._g = group
        self._w = native
        self._out = out
        self._inp = inp
        self._rb = row_bytes
        self._self_copy = self_copy  # (dst_row, src_row, rows) or None
        self._done = False
        self.recv_counts = None

    @property
    def seq(self):
        return self._w.seq

    def is_completed(self):
        return self._done or self._w.done()

    def wait(self, timeout_ms=None):
        """Blocks until the collective finished (True), or `timeout_ms`
        passed (False). Raises CollectiveError on failure."""
        if self._done:
            return True
        try:
            if not self._w.wait(timeout_ms):
                return False
        except Exception as e:  # connex_rs raises ValueError/ConnectionError/TimeoutError
            raise CollectiveError(f"collective {self._w.seq} failed: {e}") from e
        sizes = self._w.recv_sizes() or []
        rb = self._rb
        self.recv_counts = [s // rb if rb else 0 for s in sizes]
        if self._self_copy is not None:
            r = self._g.rank
            n = self.recv_counts[r] if self.recv_counts else self._self_copy[2]
            if n:
                dst = sum(self.recv_counts[:r]) if self._self_copy[0] is None else self._self_copy[0]
                self._out.narrow(0, dst, n).copy_(self._inp.narrow(0, self._self_copy[1], n))
        self._done = True
        self._out = self._inp = None
        return True


class Group:
    """A fixed-membership group (see the module docs)."""

    def __init__(self, engine, urls, timeout_ms=10000):
        if not hasattr(engine, "group"):
            raise RuntimeError("this connex_rs has no collectives (needs connex-rs with Engine.group)")
        self.engine = engine
        self._g = engine.group(list(urls))
        self.timeout_ms = timeout_ms

    @property
    def rank(self):
        return self._g.rank

    @property
    def size(self):
        return self._g.size

    @property
    def members(self):
        return self._g.members

    @property
    def broken(self):
        return self._g.broken

    def abort(self):
        self._g.abort()

    def _before(self, *ts):
        import torch

        cuda = [t.is_cuda for t in ts]
        if any(cuda) and not all(cuda):
            raise ValueError("collective tensors must all be on the GPU or all on the host")
        if cuda[0]:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(ts[0].device))
            ev.synchronize()
        return cuda[0]

    def all_to_all_v(self, out, inp, send_counts, recv_counts=None, async_op=False,
                     timeout_ms=None):
        """Variable all-to-all: rows ``send_counts[j]`` of ``inp`` (in rank
        order) go to rank j; rank j's rows land in ``out`` in rank order.
        Without ``recv_counts`` the counts are exchanged first."""
        n = self.size
        if len(send_counts) != n or (recv_counts is not None and len(recv_counts) != n):
            raise ValueError(f"counts need {n} entries (group size)")
        if out.dtype != inp.dtype:
            raise ValueError("out and inp must have the same dtype")
        _rows(inp)
        _rows(out)
        rb = _row_bytes(inp)
        if _row_bytes(out) != rb:
            raise ValueError("out and inp rows differ in size")
        send_counts = [int(c) for c in send_counts]
        if sum(send_counts) > inp.shape[0]:
            raise ValueError(f"send_counts sum {sum(send_counts)} > inp rows {inp.shape[0]}")
        cuda = self._before(out, inp)
        r = self.rank
        soff = sum(send_counts[:r])
        rsz = None
        rdst = None
        if recv_counts is not None:
            recv_counts = [int(c) for c in recv_counts]
            if recv_counts[r] != send_counts[r]:
                raise ValueError("recv_counts[rank] must equal send_counts[rank]")
            if sum(recv_counts) > out.shape[0]:
                raise ValueError(f"recv_counts sum {sum(recv_counts)} > out rows {out.shape[0]}")
            rsz = [c * rb for c in recv_counts]
            rdst = sum(recv_counts[:r])
        try:
            w = self.engine.all_to_all_v(
                self._g, inp.data_ptr(), [c * rb for c in send_counts], out.data_ptr(),
                out.shape[0] * rb, recv_sizes=rsz, copy_self=not cuda,
                timeout_ms=timeout_ms or self.timeout_ms)
        except Exception as e:
            raise CollectiveError(str(e)) from e
        work = Work(self, w, out, inp, rb, (rdst, soff, send_counts[r]) if cuda else None)
        if not async_op:
            work.wait()
        return work

    def all_to_all(self, out, inp, async_op=False, timeout_ms=None):
        """All-to-all with equal splits: ``inp`` and ``out`` rows are
        divisible by the group size."""
        n = self.size
        if inp.shape[0] % n or out.shape[0] != inp.shape[0]:
            raise ValueError("all_to_all needs equal rows in out and inp, divisible by the group size")
        k = inp.shape[0] // n
        return self.all_to_all_v(out, inp, [k] * n, recv_counts=[k] * n, async_op=async_op,
                                 timeout_ms=timeout_ms)


def create_group(endpoints, engine, device=None, backend="native", timeout_ms=10000):
    """A group over ``endpoints`` (connex-rs engine URLs, this engine's
    included, any order) using ``engine`` (a ``connex_rs.Engine``).
    ``device`` is accepted for API symmetry; tensors carry their device."""
    if backend != "native":
        raise ValueError(f"backend {backend!r}: only 'native' is implemented "
                         "(use torch.distributed for NCCL)")
    return Group(engine, endpoints, timeout_ms=timeout_ms)
