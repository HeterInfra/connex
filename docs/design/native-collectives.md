# Native collectives: design (RFC for issue #43)

Status: draft, P0 in progress. Tracking issue: HeterInfra/connex#43.

Connex today moves data between endpoints (PD, PP, RL weights, EP
recovery) and leaves fixed-group collectives to NCCL or to the serving
engine ([tp.md](../tp.md), [ep.md](../ep.md)). This page specifies the
native collective layer: what lives where, the group contract, and the
AllToAllV protocol that is the first deliverable. Later primitives
(AllGather, ReduceScatter, AllReduce) reuse the same group, sequencing and
completion machinery.

## Audit: what exists and what is reused

connex-rs (the native data plane) already has the parts a collective
runtime needs, all on one UCX worker driven by one progress thread per
process:

* identity-keyed peers (`LogicalId`, URLs `ip:port/id`), connect on first
  use, peer-death events and heartbeats;
* tagged two-sided send/receive from caller-owned host or GPU memory
  (`Endpoint::post_send_ptr` / `post_recv_ptr`); the tag is a 16-bit sender
  prefix plus a 48-bit correlation id, and the `Engine` does not use the tag
  space today;
* one-sided RMA on registered memory (`rma_async`, `rma_batch`,
  `put_signal`) and doorbell-gated put chains (`put_chain`, stream-wait
  receive pattern), used by EConnex for MoE dispatch/combine;
* `Completion` handles with timeouts, a stall watchdog and state dumps.

The reusable EConnex transport work is already in connex-rs, not in
EConnex: the put-chain hang fix (no readback GET off RDMA), the stall
watchdog and its native stack, and `CONNEX_RS_STALL_SIGNAL` are merged in
connex-rs main (PR #7, RFC connex-rs#6). EConnex's benchmark code
(`put_signal` with a counts header, padded slots, `cuStreamWaitValue32`
receivers) is experiment code; the collective layer replaces the per-peer
Python loop it uses rather than copying it. Lessons carried over:

* CUDA calls made from UCX active-message handlers can block behind a
  stream parked in `cuStreamWaitValue32` (connex-rs#6). The collective path
  therefore does not park user streams on host-written flags in P0.
* GPU RMA below 4 KiB is refused on registered memory (`gpu_rma_min`); the
  tag path has no such floor, which matters for small MoE batches.

## Ownership

* **Connex (Python)**: `connex.collectives` with `create_group`, tensor
  checks, count/offset computation, self-copy on the caller's stream, the
  `Work` handle, framework adapters, tests, benchmarks and docs.
* **connex-rs (Rust)**: the group (membership snapshot, rank order, op
  sequence), one engine command per collective per rank, posting all
  per-peer transfers from the progress thread, count exchange, error and
  timeout handling. No Python loop over peers on the hot path.
* **EConnex**: membership versions, tickets, transactional
  reconfiguration. It consumes the fixed-membership API and creates a new
  group when membership changes; Connex never swaps a participant inside a
  running collective.

## Group contract

* **Membership.** A group is an immutable list of member URLs. Rank order
  is the sort order of the members' encoded `LogicalId`s, so every member
  computes the same ranks without a coordinator. The group id is a hash of
  the sorted list; two different memberships get different ids (and
  different tag spaces).
* **Bootstrap.** Each member creates its engine, publishes its URL through
  whatever the deployment already uses (directory, front-router, a torch
  store), then calls `create_group` with the full list. Connections are
  opened on first use; `group.warmup()` connects to every member and waits
  for each link (optional, keeps connection setup out of the first
  collective).
* **Sequencing.** Every member issues the same collectives in the same
  order (as with NCCL). Each collective takes the next per-group sequence
  number; the number is part of every tag of that collective, so traffic
  of consecutive collectives never matches the wrong receive.
* **Buffers.** The caller owns input and output memory and must keep it
  alive and unmodified until the `Work` completes. No registration is
  needed for the tag path; UCX picks eager or rendezvous (zero-copy over
  RDMA or CUDA IPC where available) per message.
* **Completion and streams.** `Work.wait()` returns when every receive of
  this rank has landed and every send has completed. P0 orders against the
  caller's CUDA stream on the host: before submission the input's producer
  work is waited for with a CUDA event (not a device-wide synchronize);
  after `wait()` the output is ready for any stream. A device-side wait
  (no host block) is P1 and will not use host-written flags that a UCX
  handler could block behind.
* **Errors.** A peer failure, a transport error, a timeout or a metadata
  mismatch (a message whose length differs from the expected count) fails
  the `Work` with that error. Outstanding receives of the failed collective
  are canceled. The group is then **broken**: later collectives fail at once,
  because members may disagree on the sequence. Recovery is a new group
  (new membership or the same one), which is the EConnex hook.
* **Abort and teardown.** `group.abort()` cancels the running collective
  and breaks the group; closing the engine fails every pending collective.

## AllToAllV protocol (P0)

Inputs per rank `r` of `n`: `send_counts[j]` bytes for each destination
`j` (with displacements, contiguous by default), and optionally
`recv_counts[j]`.

1. **Count exchange** (only when `recv_counts` is not given): one 8-byte
   tagged message to each peer carrying `send_counts[j]`; one receive from
   each peer. Cost: `n-1` small sends and receives per rank, one round.
   With precomputed `recv_counts` this phase is skipped.
2. **Data**: post every receive (`recv_counts[j]` bytes at
   `recv_displs[j]`), then every send. Zero-count pairs post nothing on
   either side. Sends go to peers in rank order starting at `r+1`, so not
   every rank hits rank 0 first.
3. **Self**: the `r -> r` slice is copied locally (host memcpy in Rust, or
   a stream-ordered device copy in Python).
4. **Check**: each receive must deliver exactly the expected bytes; a
   shorter or truncated message is a mismatch error.

Tags: correlation id = `COLL_BIT | group(15 bits) | seq(31 bits) | phase(1 bit)`;
the sender prefix in the tag identifies the source.

AllToAll is AllToAllV with equal counts and no count exchange.

## Benchmarks and acceptance

`benchmarks/collectives/` (modeled on nccl-tests): per size the latency
p50/p95/p99 and algorithm and bus bandwidth (`busbw = algbw * (n-1)/n` for
all-to-all), the native batched path, a naive per-peer path (one Python
call per peer on the same engine) and `torch.distributed.all_to_all_single`
on NCCL. Correctness against an independent oracle (each rank fills its
slices with a function of source, destination and index) for uneven and
zero counts. Unsupported configurations are reported as such.

## Order of work

1. This page, connex-rs `Group` + AllToAllV/AllToAll + Python binding and
   loopback tests (connex-rs PR #8), `connex.collectives` wrapper, CPU tests
   and `benchmarks/collectives/a2a_bench.py` (this repo).
2. GPU correctness and benchmark against NCCL on 2 and 4 GPUs (CUDA IPC and
   RDMA).
3. AllGather, ReduceScatter, AllReduce with GPU reduction kernels.
4. Stream-native completion, CUDA graphs, topology-aware algorithms,
   ProcessGroup adapter.
