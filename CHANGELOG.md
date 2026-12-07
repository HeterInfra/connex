# Changelog

## Unreleased

- RL weight sync: chunk relay. Readers that start pulling together form a chain behind the trainer,
  each reading chunks from a reader that is still receiving, instead of all reading the trainer, so
  the trainer sends the model once. Same A40 host, 16.06 GB, two receivers: 1.82 s -> 0.96 s (NCCL
  broadcast 0.83 s); across hosts (trainer on one node, two receivers on another) 2.75 s -> 2.26 s.
  The registry prefers the closest free source (host, then PCIe path) and refuses loops; a reader
  whose upstream fails, leaves or stalls (`CONNEX_RL_CHAIN_STALL_S`, 30 s) continues elsewhere from
  where it stopped. `CONNEX_RL_CHAIN=0` keeps the old tree. Older subscribers and registries keep
  working (no relay between them).
- RL weight sync: when the source and the reader share a host and their GPUs can peer, the reader
  copies the source's arena GPU to GPU through a CUDA IPC handle published with the version, instead of
  reading it through the NIC. 1.75-1.8x faster on one A40 host (16.06 GB, two receivers: 3.25 s ->
  1.82 s); NCCL broadcast is still faster there (0.83 s, see `docs/results.md`). The mapping is closed
  after each pull, so a dead source's GPU memory is not kept alive; any failure falls back to the RDMA
  read of the same source. `CONNEX_RL_CUDA_IPC=0` turns it off; host arenas always use RDMA. Works with
  an older registry (the handle is an extra field). The CUDA IPC helpers of the PP link moved to
  `connex.cudaipc`. `weight_sync_bench.py local` now honours `--pub-buffers` and stops when the trainer
  process dies instead of waiting for the timeout.
- vLLM PP, one instance per stage: the stage server takes `vllm serve`'s defaults for `max_num_seqs` and
  `max_num_batched_tokens` (it used the engine defaults, 128 sequences, and failed with "No free indices"
  under more load than that); a step whose route has no live replica for a stage no longer crashes the
  sampled-token send during a failover; on a host without a GPUDirect RDMA driver (`nvidia_peermem`) the
  first cross-host transfer of hidden states stops the process with a clear error instead of letting UCX
  touch GPU memory from the CPU (SIGSEGV). `CONNEX_PP_REQUIRE_GDR=0` skips that check (#42).
- vLLM PP: expert parallelism inside pipeline stages (MoE) is verified on GPUs. Qwen3-30B-A3B, PP=2 with
  TP=2 + EP per stage, both plugin modes: greedy output identical to a PP=1 TP=2 + EP server and to stock
  vLLM PP (20/20 prompts, `--enforce-eager`). With CUDA graphs on, stock vLLM PP is not deterministic
  between fresh servers, and Connex stays inside that spread. No code change was needed. New gate
  tooling in `benchmarks/pp_upstream/ep_gate`; notes in `integrations/vllm/README.md` and
  `docs/results.md` (#41).

## 0.3.0

This release removes the pre-0.2 endpoint stack that no supported path
used (about 12k lines), fixes the defects found in a full review of the
code (issues #30-#40), and speeds up the PD, RL, PP and control-plane hot
paths. `connex-ai[rs]` still accepts `connex-rs>=0.1.6`; batched reads need
0.1.7 or later, and the submodule and Docker default are at connex-rs
v0.1.9 (batched reads wait on the last op; teardown also runs when the
progress thread panics; the 256 KB TCP segment size applies on UCX >= 1.17,
1.8 -> 5.6 GB/s for 64 MiB TCP gets on UCX 1.20).

**Upgrade notes:**

- Upgrade all pipeline stages together. The ZeroMQ fallback now sends one
  message per step with raw tensor frames and a correlation id (older
  receivers cannot read it; `CONNEX_PP_ZMQ_RAW=0` keeps `torch.save` frames
  for them). The GPUDirect wire adds an integrity stamp that older receivers
  ignore, so they keep working, but only upgraded receivers check it.
- `/sessions/{sid}/migrate` and `/sessions/drain` now require loopback or the
  admin token (`CONNEX_SESSION_ADMIN_TOKEN` / `--admin-token`).
- vLLM PP: the KV cache comes out smaller by the pipeline link's memory
  (send/receive rings and channel rings), which used to sit outside
  vLLM's memory budget; `CONNEX_PP_PROFILE_HOLD=0` restores the old sizing.

**Performance**

| Path | 0.2.1 | 0.3.0 |
|---|---|---|
| PD host staging, 64 fragmented blocks x 32 layers x K/V (A40), engine-thread time | 57.7 ms | 0.73 ms (6.2 ms until done) |
| PD host staging, 512 fragmented blocks (1 GB) | 392 ms | 3.7 ms (47 ms until done) |
| connex-rs read of 32768 x 4 KiB (mlx5 RDMA loopback), wall / caller CPU | 50 / 50 ms | 43 / 14 ms |
| PD registered-memory check, 1024 fragmented blocks | 68 ms | bisect, O(ops log spans) |
| PP ZeroMQ fallback, 3-stage CPU chain, small / 4 MiB tensors | 5.4 / 43 ms per step | 0.63 / 19 ms |
| PP host-buffer path, live send buffers after 1000 steps | 2985 (growing) | ~780 (flat) |
| vLLM PP stage-0 control sends, 3 peers x 20 KB, engine time per step | 2.3 ms | 0.13 ms |
| Front-router register at 2000 routes (old client / compact) | 23 ms | 0.9 / 0.1 ms |
| Worst heartbeat during a 5000-route re-registration storm | 666 ms | 44 / 11 ms |
| EP plan_repair, 58 x 256 x 288 table, no moves | 177 ms | 8 ms |
| PD take_finished with 20k holds, per engine step | 14 ms | 0.6 us |

**Breaking:** the following modules are gone, together with their names in
the lazy `connex.<Name>` exports: `epc_v3`, `epc_v31`, `epc_api`,
`ucx_transport`, `gpu_fastpath`, `mooncake_integration`, `mobility_control`,
`mobility_dataplane`, `qos_scheduler`, `stream_manager`, `cutover_fsm`,
`route_table`. The fork's UCX communicator
(`integrations/vllm/connex_communicator.py`, `BACKEND=connex`) and the
`connex-ai[ucx]` extra (ucx-py) are removed; the image no longer installs
ucx-py. Use connex-rs (`connex-ai[rs]`) or ConnexTE (Mooncake) instead.
`connex.protocol` keeps only `LogicalEndpointID` and `PDRole`. (#24, #25)

### Performance

- PD/RL reads over connex-rs post the whole op list in one call
  (`Engine.transfer_batch_sync`, connex-rs >= 0.1.7; 0.1.8 waits on the last
  op first). mlx5 RDMA loopback, 32768 x 4 KiB: wall 50 -> 43 ms, caller CPU
  50 -> 14 ms. Older connex-rs or `CONNEX_RS_BATCH=0` keeps per-op reads. (#39)
- PD host staging moves fragmented blocks with one gather + scatter per 64 MiB
  chunk through the pinned mirrors' device mapping, instead of one memcpy per
  range. A40, 32 layers x K/V: 64 fragmented blocks 57.7 -> 0.73 ms on the
  engine thread (6.2 ms until done); 512 blocks 392 -> 3.7 ms (47 ms done).
  `CONNEX_PD_STAGING_VECTOR=0` restores the per-range copies. (#39)
- vLLM PP: stage 0's EXEC/SAMPLE sends leave the engine thread (one ordered
  sender per downstream replica; 3 peers, 20 KB: 2.3 ms -> 0.13 ms of engine
  time per step). `CONNEX_PP_ASYNC_CTRL=0` sends inline. (#39)
- vLLM PP: the KV cache is sized around the pipeline link's GPU memory. vLLM
  takes its memory snapshot after the PP group (with its send/receive rings)
  exists, and the channel rings come after the KV cache, so both came out of
  the activation headroom. The worker now holds their size while vLLM
  profiles and releases it once the KV cache is allocated
  (`CONNEX_PP_PROFILE_HOLD=0` to disable, `CONNEX_PP_CHAN_RESERVE_MB` for the
  channel-ring part). (#39, #28)
- Front router: route JSON is cached per route and per model and spliced into
  replies (old clients get identical bytes); new clients ask for a compact or
  empty register reply. 2000 routes: 23 ms -> 0.9 ms (old client) / 0.1 ms
  (compact) per register; worst heartbeat in a 5000-route re-registration
  storm 666 ms -> 44 / 11 ms. Replies carry `router_id`, so clients resync
  after a router restart instead of trusting a stale seq. (#39)

- PP host-buffer path (transfer engine without GPUDirect): send buffers are
  now freed as soon as their 1 s RDMA-read hold expires, from a deadline
  queue drained on every send and at close. Before, one worker freed one
  buffer per second, so live buffers grew with every step (2985 after 1000
  steps on a 3-stage chain) and steps slowed down; now they level off at
  about one second's worth. `CONNEXTE_HOST_FREE_HOLD_S` sets the hold. (#32)
- PP ZeroMQ fallback: tensors travel as raw bytes (dtype and shape come from
  the tensor metadata) instead of `torch.save`/`torch.load`, and the metadata
  is pickled once per step. A 3-stage CPU chain went from 5.4 to 0.63 ms per
  step with small tensors and from 43 to 19 ms with 4 MiB tensors. Receivers
  still read `torch.save` frames; `CONNEX_PP_ZMQ_RAW=0` makes a sender emit
  them for older receivers. (#37)
- PD: the check that every KV read lands in registered memory bisects the
  registered spans instead of scanning all of them for every op (it cost
  about 68 ms per pull at 1024 fragmented blocks). (#38)

### Fixes

- vLLM PP: same-host CUDA IPC is chosen only when both stages can see each
  other's GPU and address it peer to peer (identities published in
  /dev/shm). Stages in separate containers with one GPU each shared the IP,
  picked IPC and crashed on the first step; they now use RDMA. (#40)
- PD: a release that arrived while `KVProducer.hold` was staging no longer
  leaves the blocks pinned for `retain_s`; direct GPUDirect KV reads wait for
  engine work queued before the pull (async scheduling could write the
  blocks after the pulled KV landed); heterogeneous-TP pulls on connex-rs
  refuse small head pieces before building the op list. (#38)
- EP/RL: SGLang map writes use their pinned copies; vLLM async-move polling
  backs off to 100 ms; `plan_repair` is linear per layer (177 -> 8 ms on a
  58x256x288 table); the CPU RL publisher arena is pinned and host arenas
  are synchronised before readers see a version. (#38)
- vLLM PP adapter: an ABORT between `take()` and the post no longer hangs
  the receiver (blocking waits also give up after
  `CONNEX_PP_RECV_TIMEOUT_S`, default 300 s); receive channels of departed
  upstream peers are retired; sampled tokens on the slow path use pinned
  non-blocking copies; `_SampledFiller` gives up after
  `CONNEX_PP_SAMPLED_TIMEOUT_S`. (#38)
- Front router: route changes and their events are ordered under one lock,
  so a late UNHEALTHY/DEREGISTERED can no longer follow a recovery; stuck
  MIGRATING/DRAINING routes expire and stale migrations are reaped;
  re-registration backs off with jitter. (#38)
- Serving: the proxy cancels requests whose client disconnected, the
  last-resort replica no longer fails instantly, non-streaming `n>1` keeps
  every choice, and endpoints are probed independently; the PD router
  reacts to `endpoint_unhealthy`; `DirectoryClient.lookup` keeps its cache
  across unrelated events; `elastic.ZmqTransport` locks per endpoint. (#38)
- **Behaviour change:** `/sessions/{sid}/migrate` and `/sessions/drain` now
  need loopback or the admin token (`CONNEX_SESSION_ADMIN_TOKEN` /
  `--admin-token`), like the PD router's admin routes. (#38)
- PP (GPUDirect, K=1): the send path no longer reads the stage's ROUTER
  socket to collect ring acks. Callers that send and receive on different
  threads (the vLLM fork's stage 0 with its default asynchronous send) had
  two threads inside one ZeroMQ socket, which aborts libzmq
  (`router.cpp:344`) or loses frames. Acks are now read only by the receiving
  thread; the ring bookkeeping is locked. (#30)
- PP (GPUDirect): each payload carries a 16-byte stamp (token, step id), and
  the receiver checks it after the read. A send region reused before the
  receiver read it (no ack within `CONNEXTE_GDR_ACK_TIMEOUT_S`) used to hand
  back the later step's bytes with this step's shape and no error; now the
  step is dropped with an error log and recovered by the normal retry. The
  stamp is flagged after the G2 fields, so older receivers ignore it;
  `CONNEXTE_GDR_STAMP=0` turns it off. Reused regions are logged. (#31)
- PP ZeroMQ fallback: steps carry their correlation id, and the receiver
  applies the same rules as the signal path (late, abandoned and stale steps
  dropped; a retried step answered from the reply cache). Before, one
  timed-out step made every later reply the previous step's (#33), and
  `CONNEX_PP_INFLIGHT>1` never completed a step (#34).
- PP: `recv_step(corr, timeout_s)` honours `timeout_s` at
  `CONNEX_PP_INFLIGHT=1`, so `Stage0Link(recv_timeout_s=...)` retries when
  asked; before, K=1 always waited the endpoint default (8 s). (#35)
- `connex.pp.testing.LoopbackTransferEngine` no longer fails with
  "dictionary changed size during iteration" when a peer reads while this
  engine allocates or frees. (#36)
- RL weight sync and the SGLang PD backend now set `UCX_TLS=^cuda_ipc` like
  PD and PP, so a reader on the same host no longer keeps a dead peer's GPU
  memory mapped; RL also honours `CONNEX_RS_NET_DEVICES`. All four call
  `connex.pd.dataplane.setup_ucx_env`. (#21)
- PP: several stage-0 replicas can share one downstream chain on the ZeroMQ
  fallback path (`CONNEX_PP_BACKEND=zmq`, or no transfer engine), as they
  already could with connex-rs or Mooncake. Before, stage 0 did not stamp
  `__stage0_endpoint__` on that path, so the last stage sent every reply to
  one stage-0 replica. Now stage 0 stamps it, middle stages forward it, and
  the last stage replies to the stage 0 that sent the step. A new end-to-end
  test covers two stage-0 replicas over a shared stage 1 and stage 2 on both
  paths.
- PP, ZeroMQ fallback: a step is now one multipart message instead of a
  header message plus one message per tensor. With several upstream peers,
  their messages could interleave at the receiving stage ("Invalid magic
  number"). Receivers still accept the old layout, but a receiver older than
  this release cannot read the new one, so upgrade all stages together.
- PP, ZeroMQ fallback: recv returns None after the recv timeout
  (`CONNEXTE_RECV_TIMEOUT_MS`), like the transfer-engine path, instead of
  blocking forever, so a stage worker can retry or stop.

### Other changes

- The CPU examples (`examples/mobile_endpoints.py`,
  `examples/two_stage_pipeline.py`, `examples/cpu_demo.sh`) run over the new
  `connex.elastic.ZmqTransport`.
- Removed the UCX-only benchmarks (`elastic_bench.py`,
  `run_elastic_matrix.sh`, `summarize.py`, `ucx_bandwidth.py`) and the design
  notes that described the removed code; docs and the architecture figure
  no longer point at removed modules. (#26)
- Removed unused `StageLink.send_abort` / `send_control`. (#24)

## 0.2.1

This release speeds up the control paths of PD, RL and EP, makes PP
failure handling faster and quieter, and fixes several correctness holes
found in review (issues #3-#20). `connex-ai[rs]` still accepts
`connex-rs>=0.1.6`; the submodule and the Docker default are now at
connex-rs v0.1.7, whose shared put flush raises the small-put rate
1.6-2.2x.

**Upgrade note:** the front router now defaults to a 3 s lease, and clients
heartbeat every 1 s. A client older than 0.2.1 heartbeats every 10 s and
is marked unhealthy between heartbeats. Run such clients with
`CONNEX_HEARTBEAT_INTERVAL_S=1`, or set `CONNEX_HEARTBEAT_TIMEOUT_S=30` on
the router.

**Performance**

| Path | 0.2.0 | 0.2.1 |
|---|---|---|
| PD pull control path (acquire, read, release; loopback) | 0.83-0.87 ms | 0.27-0.34 ms |
| PD pull from 2 / 4 / 8 prefill TP ranks (20 ms per read) | 45 / 85-90 / 172-178 ms | 22-23 / 24-25 / 28 ms |
| PD ready pull queued behind a 50 ms staged copy | 45.9 ms | 0.5-0.7 ms |
| Front-router failure detection (defaults) | 34.7 s | 3.46 s |
| PP hung stage (worker stopped, control alive) detected | 62.8 s | 12.6 s |
| PP requests completed in a 100 s window with a hung stage | 80 | 176 |
| PP head ready with one configured replica down | 64 s | 52.5 s |
| RL publish wait while another stream runs a 160 ms kernel | 160 ms | 0.3 ms |
| RL GPU memory on a non-relaying member (4 GiB model) | 8 GiB | 4 GiB |
| EP expert checksum (48 layers x 3 tensors x 32 slots) | 233 ms | 31 ms |

The PD, EP and RL rows are microbenchmarks on one 4-GPU A40 host, run
against 0.2.0 on the same host. The PP rows come from PP=2 runs
on upstream vLLM that stop or kill a stage-1 replica. RL pulls stay at
about 7.9 GB/s between two GPUs of one host, and 8.35 GB/s from host
memory across hosts over RDMA, in both versions: four 64 MiB reads in
flight already fill the link.

**PD (`connex.pd`)**
- Control sockets are pooled per producer. Each acquire, meta or release
  used to pay a TCP connect. A socket that timed out is closed, never
  reused (#9).
- The producer serves with a ROUTER socket (REQ clients are unchanged). An
  acquire that waits for a staged copy is parked and answered when the copy
  completes, so the requests behind it are no longer held up (#11).
- A request whose KV is spread over several prefill TP ranks pulls from
  all of them in parallel (#8).
- Host staging: `stage_in` is ordered after the work already queued on the
  engine stream. The side stream is non-blocking, so a step queued earlier
  could write the blocks after the KV landed (#3).
- A control timeout no longer discards cached peer metadata. Producers
  report an incarnation id, and a restart at the same address is detected
  by it (#5).
- A control reply that fails to decode closes the socket and counts as
  unreachable (#20).

**PP on upstream vLLM**
- Failure events are handled off the event thread. A failover that waits
  for a replacement no longer delays the failure events of other stages.
  Events older than the replica's current incarnation are dropped without
  a ping (0 instead of about 230 "ignoring failure event" lines per
  rejoin) (af31375).
- The step timeout follows measured step times:
  max(`CONNEX_PP_STEP_TIMEOUT_MIN_S` (10 s), 20 x the slowest recent step
  that scheduled at least as many tokens). It is capped by
  `CONNEX_PP_STEP_TIMEOUT_S` (60 s), which also applies to a step larger
  than any measured one (#15, #18).
- The watchdog re-HELLOs down replicas with backoff (2 s doubling to 30 s)
  and logs only state changes. Log lines over three outages: 704 to 16
  (#14).
- The startup settle wait ends one grace period (`CONNEX_PP_SETTLE_GRACE_S`,
  1 s) after every stage has a live replica (#16).
- Stage servers log a startup timeline (imports, engine config, engine
  core, control link) for restarts in place.

**RL weight sync (`connex.rl`)**
- The publisher retires its copy before it overwrites the copy. A reader
  that was assigned after the wait timed out could otherwise read torn
  weights (#4).
- Waits use an event on the current stream, not a full-device
  synchronize (#12). Memory is synchronized before the NIC writes into a
  freshly allocated arena.
- Optional pinned host arena (`arena="host"`, `CONNEX_RL_ARENA=host`) and
  `relay=False` (`CONNEX_RL_RELAY=0`): either one avoids a second
  full-weight copy in GPU memory (#10).
- Pulls keep a rolling window of chunk reads in flight (default 16) (#7).

**EP (`connex.ep`)**
- The expert checksum is computed on the device and copied back once, in
  chunks of at most 64 MiB of float64. This avoids one host sync per
  expert per layer, and the transient memory of a one-shot float64 copy
  (+75 MiB instead of +960 MiB for a Qwen3-30B-A3B-sized rank) (#13, #19).
- Expert moves wait for the current stream, not the whole device (#12).

**Front router**
- Defaults: 3 s lease, 10 s unhealthy grace, 1 s client heartbeat (was
  30 s, 60 s and 10 s) (#6).

## 0.2.0

Summary of the changes since 0.1.1: pipeline parallelism now runs on
upstream vLLM through a plugin (no fork), with GPU-driven cross-host hops
over connex-rs `put_chain`, same-host hops over CUDA IPC, one endpoint per
TP rank, and faster failover and restart; tensor parallelism treats a TP
group as one mobile endpoint with group-level recovery; `connex.ep` adds
expert parallelism (MoE) with placement epochs, expert moves and EP-group
failover on vLLM and SGLang; PD, TP and EP are validated across hosts and
mixed GPUs; `import connex` no longer loads torch or vLLM; a full security
and robustness review removed pickle from network receive paths and added
control-frame HMAC and admin auth; `connex-ai[rs]` now requires
`connex-rs>=0.1.6,<0.2`. Details follow.

**connex-rs 0.1.6**
- `connex-ai[rs]` requires `connex-rs>=0.1.6,<0.2` (fast connect, fenced
  `put_chain`, idle CPU, listen-address checks); the submodule and
  `docker/Dockerfile` default (`CONNEX_RS_REF`) are at v0.1.6.

**PP fix round (failover gap, false failures, control-port auth)**
- PP failover: a receiver's channel waits (push channels across hosts,
  CUDA IPC channels on one host) stayed registered only until the matching
  `done()` was queued, not until the stream had passed them. The wait and
  the `done()` are queued back to back, so an abort found nothing to
  release, and stage 0 stayed blocked on the sampled tokens of the replaced
  replica until that replica's process was gone (0.3-0.8 s into the
  failover). Waits now stay pending until their flag is reached. Largest
  no-token window across hosts: PP2xTP2 0.34-0.40 s (was 0.64-0.69 s, and
  1.35 s on the first failover onto a spare that had never served), PP=2
  0.36-0.39 s in 8 of 9 kills (one 0.72 s).
- PP: a stage that loses a worker tells stage 0 (`DYING`) before it exits,
  so the failover does not wait for its connections to close (~0.1 s).
- PP stage server: a failure event about a live stage 0 (a heartbeat missed
  under load) released the owner, and the same owner's next step then
  dropped every request the stage held; the runner lost their state and the
  stage died on the next step (with no spare, all requests hung). The owner
  now keeps its requests when it comes back.
- PP stage server: a replica that had been failed over while alive and was
  chosen again kept the requests of the old epoch in its runner (slots that
  never freed). A step of a newer epoch now finishes every request the
  stage still holds (merged into that step's `finished_req_ids`; the runner
  finishes before it adds, so a request resumed in the same step is added
  cleanly). Stage 0 forgets a replica's reported progress when it comes back.
- Security: control frames between the stages (pickled vLLM step objects)
  carry an HMAC-SHA256 tag with a per-pipeline key (`CONNEX_PP_SECRET` or
  `CONNEX_PP_SECRET_FILE`); frames without a valid tag are dropped before
  unpickling. A control endpoint refuses to start without a key unless
  `CONNEX_PP_AUTH=off`. `docker/launch_stage.sh` can generate the key in a
  shared volume (`CONNEX_PP_SECRET_PATH`, used by docker-compose),
  `deploy/k8s/manifests.py` reads it from the Secret `PREFIX-pp-auth`
  (`--pp-auth-secret NAME`; `--pp-auth-secret-create` emits one). Cost: 3-7 us
  per frame at decode-step sizes, about 28 us at 26 KB. See SECURITY.md.
- Stage 0 re-resolves replica names off its lock during a failover (a slow
  DNS lookup no longer holds OUT/HELLO_OK handling).
- `docker/Dockerfile` builds again on the current vLLM image (CUDA 13): UCX
  1.20.0 (1.18.1 does not compile against CUDA 13), the NVML headers UCX
  needs are installed from the image's CUDA repository, and Mooncake and
  ucx-py are picked for the image's CUDA major version
  (`UCX_PY_PKG`/`MOONCAKE_PKG=auto`; on CUDA 13 ucx-py is left out, no
  build exists, it only serves the legacy UCX backend).
  `VLLM_PRECOMPILED_WHEEL_LOCATION` lets the build use a pre-downloaded vLLM
  wheel. Built (`BASE_IMAGE=vllm/vllm-openai:v0.31.0`) and run through
  `deploy/k8s/manifests.py pipeline` on one node: 16/16 greedy requests, and
  16/16 with the active stage-1 pod force-deleted, 0 of 9,600 tokens off the
  argmax.
- `CONNEX_PP_TRACE=1` also records worker step calls, chain completions,
  failure events, aborts and a wall-clock anchor per file, so traces of
  several hosts can be merged.

**Performance**
- `import connex` no longer imports torch, vLLM or UCX: the package
  resolves its public names lazily. On one host, `import connex` went from
  about 4.5 s to 30 ms, and `--help` of `connex-front-router`,
  `connex-directory` and `connex-pd-router` from about 4.5 s to 0.08 to
  0.2 s.
- `docker/launch_stage.sh`: `KV_CACHE_MEMORY` passes
  `--kv-cache-memory-bytes`, which skips vLLM's profiling passes; restart in
  place of an 8B stage takes 24 s instead of 28 s.
- PP stage restart: the READY announce goes to every remembered stage 0 in
  parallel, newest first (a stale one no longer delays the live one), and
  stage 0 logs `announced itself` when it was the announce that brought the
  replica back (the old check read a field the stage never sends).
- Tests: the PD group lease test no longer flakes on a loaded machine.

**Cross-host round: fixes**
- PP over connex-rs: UCX_NET_DEVICES is no longer pinned to the RDMA device
  and its IPoIB interface when the endpoint's address is on another
  interface (127.0.0.1, a pod or bridge network). The interface that carries
  the address is listed too. Before, every connect on such an address
  joined, failed with "Destination is unreachable" and failed again on
  each retry (the push-channel tests hung on hosts whose default address is
  not on IPoIB).
- PP stage 0 re-resolves the host names of replicas it has lost
  (`docker/launch_stage.sh` exports the names as `CONNEX_PP_STAGE_NAMES`).
  A recreated downstream pod comes back under its Service name at a new IP.
  Before, stage 0 kept sending HELLO to the old address, so the replica
  never came back.
- The HELLO that stage 0 sends while waiting for a replacement carries its
  control URL, as the other HELLOs do.
- `docker/Dockerfile` builds connex-rs v0.1.5 by default (was v0.1.0, whose
  `put_chain` has no cancel word, so cross-host push was silently off).
- `CONNEX_PP_TRACE=1` writes per-step timestamps through EXEC, stage server,
  workers and OUT; `benchmarks/pp_upstream/trace_steps.py` merges them.
- Tests: `test_launch_stage.py` no longer needs connex installed in the
  interpreter (it passes the checkout on PYTHONPATH).

**Full review: fixes**
- Security: `connex.ucx_transport` no longer unpickles received payloads (a
  strict GDIR header parser; dtypes without a GDIR code go the bytes path
  instead of being sent as float32). The PP link (`connex.adapters.vllm.pp`)
  unpickles plain data only, and the EP mover only CUDA IPC handles.
  `connex-directory` binds `127.0.0.1:5555` by default (pass `--bind
  0.0.0.0:5555` for other hosts). `connex-pd-router` admin routes
  (`/pd/drain`, `/pd/undrain`) need loopback or `--admin-token` /
  `CONNEX_PD_ADMIN_TOKEN`. The vLLM PD connector's KV control channel binds
  the advertised IPv4 host (`bind_ip` overrides). SECURITY.md lists every
  listener and what is still unauthenticated (PP stage control sockets
  still unpickle peer frames: keep them on a private network).
- Resume proxy: a stream that breaks after the last token (finish_reason or
  `max_tokens` reached) completes instead of resuming past the end or
  reporting a failure; a replica whose blacklist expired is usable again
  with probing off; `max_completion_tokens` is honoured when `max_tokens`
  is null.
- PD: a late release from a decode instance the request moved away from no
  longer frees the prefill hold the new reader is pulling from; the vLLM
  connector closes its data plane on shutdown.
- PP: a malformed message no longer kills the link receive thread; channel
  maps are guarded against the abort and event threads; a BUSY failover
  runs off the control thread; the watchdog step timer starts at SAMPLE;
  chains of an already aborted epoch start cancelled; `connex.pp`
  endpoints with GPUDirect acks close without hanging.
- RL: readers of an arena that the publisher overwrote after a timeout are
  told (`stale`) and re-read instead of loading torn weights; a reader that
  dies mid-pull gives its load back; `receive_weights` syncs only CUDA
  devices (failed on CPU workers).
- EP: a failed move releases its staged slots. Agent sessions honour
  `session_ttl_s`.
- Core: directory control calls drop late replies of timed-out requests and
  are serialised; the front router guards cutover/abort states, applies a
  cutover under the route lock and stops its threads before closing
  sockets; `ProtocolHeader` round-trips; `epc_client` closes only the
  exact replica's connections; `ElasticPeerSet.stop` closes draining
  endpoints; dual-path cutover sets its start time.
- Tests: vLLM-dependent PP tests skip when the local vLLM build does not
  load; the fast-hash timing test uses best-of-N; benchmark scripts only
  signal the caller's own processes.

- `connex-ai[rs]` requires `connex-rs>=0.1.5,<0.2` (`Engine.put_chain` with a
  cancel word and cyclic comparisons, GPU RMA below the zero-copy threshold
  rejected); submodule at connex-rs 0.1.5 (unreleased).

**PP on upstream vLLM: review fixes** ([`docs/results.md`](docs/results.md#13-pipeline-parallelism-on-upstream-vllm-no-fork))
- Cross-host pushes and reads from GPU memory are padded to 4 KB: smaller
  ones segfaulted in UCX (seen with Qwen2.5-0.5B at batch 1).
- A failed push chain is reported to the receiver (CHANFAIL; a hidden-state
  hop stops the receiving stage so the pipeline fails over, sampled tokens
  are resent the slow way); a failed read or a push on an unknown channel
  of a live epoch no longer runs on garbage; a same-host sampled-token
  channel timeout raises.
- Stage 0's watchdog also fails over a stage that answers pings but is
  stuck on a step. Ring frees no longer wait behind one stuck chain; ring
  allocation and chains have deadlines; channels to peers that leave the
  route are retired; aborted epochs release channel waits and cancel their
  pending pushes.
- Sampled-token push channels: one per sender (not per epoch), with flow
  control (gate) and no reuse of a staging slot still being read; a payload
  that arrives before its receive registers is no longer lost.
- Flag counters wrap safely (cyclic comparisons, releases written ahead of
  every awaited count and re-asserted while streams still use a retired
  channel; no cancel value inside the counter range).
- One port layout (`connex.adapters.vllm.pp.ports`): TP rank 1 of stage k no
  longer collides with stage k+1. Default ports changed (control
  47000 + 1000·stage + 16·replica, data + 1 + TP rank).
- Faster failover: the route's endpoints warm the hops to spares, ABORT is
  sent asynchronously, the last stage compiles the top-k/top-p kernels at
  start, a restarted replica announces itself to stage 0. Largest
  no-token window across hosts 0.4-0.5 s (TP=2: 0.9-1.1 s; was up to 2.6 s).
- Pruned leaking state (retired push channels, announcements, stale inbox
  items). `failover_load.py` reports `no_token_window_s`.
- Benchmarks re-run with the same KV size for NCCL and Connex: TTFT on par.

**Upstream vLLM is the default for pipeline parallelism** ([`docs/deploy.md`](docs/deploy.md))
- `docker/Dockerfile` (`PP_ENGINE=upstream`, default) builds on
  `vllm/vllm-openai:latest`, merges the branches of vllm#63897/#63898/#63899
  into vLLM main and installs it with the precompiled kernels
  (`VLLM_INSTALL=precompiled|source|none`); `PP_ENGINE=fork` keeps the
  external-PP fork build as a legacy option.
- `docker/launch_stage.sh` starts upstream stages (`PP_STAGES`,
  `CONTROL_PORT`); `docker/docker-compose.yml` is a 2-stage pipeline with two
  stage-1 replicas (the fork demo moved to `docker/docker-compose.fork.yml`);
  `deploy/k8s/manifests.py --engine upstream|fork`, `--stage-replicas`.

**Pipeline parallelism on upstream vLLM** ([`integrations/vllm/README.md`](integrations/vllm/README.md#upstream-vllm-no-fork), [`docs/results.md`](docs/results.md#13-pipeline-parallelism-on-upstream-vllm-no-fork))
- `connex.adapters.vllm.pp`: `ConnexPPGroup` (`--pp-group-cls`; hidden
  states and the V2 runner's sampled tokens over connex-rs, the receiving
  stream waits on a host flag instead of the CPU), `ConnexPPWorker`
  (`--worker-cls`), `ConnexPPExecutor` (`--distributed-executor-backend`:
  stage 0 drives stage instances with replicas, fails over on connex-rs
  peer-failure events, reports the lost KV so vLLM recomputes) and the stage
  server `python -m connex.adapters.vllm.pp.stage`.
- Needs vLLM main with the three changes of RFC vllm#63818
  (`--pp-group-cls`, `--pipeline-stage-rank`, `KVConnectorOutput.lost_kv_req_ids`
  / `lost_all_kv`); the fork path is unchanged.
- `benchmarks/pp_upstream/`: per-hop latency of vLLM's PP API (NCCL vs
  connex-rs), failover under load.
- Same-host stage pairs over CUDA IPC with stream wait/write on shared
  pinned flags (`connex.adapters.vllm.pp.ipcchan`, `CONNEX_PP_CUDA_IPC`):
  on par with NCCL end to end, 32 MB per hop 0.80 ms vs 1.54 ms; safe unmap
  of a dead peer's ring; failure events confirmed with a ping. Kill
  comparison with stock vLLM under a restart loop in `docs/results.md`.
- Fixes: steps wait until every stage has a live replica (a step launched
  with a hole in the route hung stage 0's TP ranks in the sampled-token
  broadcast; PP2 x TP2 failover now completes all requests, with and without
  a spare); the stage server exits within 50 ms when a TP rank dies; failure
  events right after a rejoin are confirmed with a ping; stale flag files of
  killed processes are removed.
- Between hosts, receives wait on the CPU instead of on a stream released by
  a Python thread (deadlock with GIL-holding device syncs seen in a
  cross-host failover); about 5 ms per token at PP=2, C=1;
  `CONNEX_PP_XHOST_STREAM_WAIT=1` to opt out.
- Between hosts, the sender's NIC now releases the receiver's stream
  (`connex.adapters.vllm.pp.rdmachan`, needs
  connex-rs>=0.1.4, `Engine.put_chain`): the receiver owns the slots and flags, the sender's
  stream rings a doorbell and connex-rs writes the data, reads it back and
  writes the flag, so no Python thread on either side is on the data path.
  Two hosts, PP=2: 28.32 ms TPOT at C=1 (NCCL 28.28, CPU waits 34.2), C=32
  within the run-to-run spread of NCCL, also for PP=2 x TP=2;
  `CONNEX_PP_RDMA_PUSH=0` falls back to reads with CPU waits. 20 kills (12
  across hosts, including a TP=2 replica taking over on another host): every
  request completed, 0 tokens off the argmax.
- One stage per instance with TP > 1: every TP rank is a pipeline endpoint
  and exchanges the hidden states with the same rank of the next stage (no
  broadcast of the received hidden states over the TP group;
  `CONNEX_PP_TP_ENDPOINTS=0` restores it). Mean TTFT at C=32 10% lower;
  throughput the same within the spread.

**Across hosts and mixed GPUs** ([`docs/results.md`](docs/results.md#12-across-hosts-and-mixed-gpus), [`docs/design/multi-host-validation.md`](docs/design/multi-host-validation.md))
- PD (vLLM, SGLang), TP PD and EP validated with instances on different
  nodes over 100 Gb InfiniBand: on par with NIXL / Mooncake, decode and
  prefill kills, pool scaling and TP rank kills complete every request with
  0 off-argmax tokens (one near-tie token in a request untouched by a kill).
- PD host staging (`connex.pd.host_staging`, `CONNEX_PD_HOST_STAGING`,
  default `auto`): on a host without GPUDirect RDMA the KV cache is mirrored
  in pinned host memory and read with one-sided RDMA between host buffers
  (before: UCX over TCP). RTX A6000 prefill -> A40 decode at QPS 4: TTFT p50
  5.8 s -> 0.53 s, 414 -> 488 tok/s.
- `connex.ep.groups.RankDeathWatcher`: fails an EP group when connex-rs
  reports one of its ranks dead, wherever the rank runs (0.29 s across
  nodes; the health probe alone never noticed); `EPGroup(on_rejoin=...)`.
- EP/RL connex-rs transport defaults `UCX_ZCOPY_THRESH` to 4 KB: the first
  cross-node expert move crashed the receiving rank in UCX wire-up.
- `benchmarks/pd/local_pd.py --hosts` / `tp_experiments.py --hosts`: run
  PD deployments across hosts through any shell prefix (`ssh`, `kubectl
  exec`); `tp_experiments.py scale` (pool add/drain/stop under load) and
  `kill --rank -1` (whole instance); `CONNEX_PD_PORT_OFFSET`; NIXL
  side-channel host set for cross-host runs; pool files written atomically.

**Expert parallelism (MoE) with recovery and elasticity: `connex.ep`**
- `PlacementTable`: versioned expert placement (expert -> physical slots on
  EP ranks, replicas, rank states up / draining / down, routable masks),
  epochs applied only at a step boundary, repair planning after a rank fails
  or drains (destination on a live rank, source a live replica or the
  checkpoint), warm-standby replicas (`active_replicas`).
- `ExpertStore`: a rank's expert weights registered with connex-rs; experts
  move between ranks with one-sided reads straight into the destination slot.
- `EPController`: two-epoch reconfiguration (route around, copy, route to the
  new copies) for fail / drain / join / migrate; a move whose source dies is
  re-planned.
- `EPGroupSupervisor`: replica-level recovery for engines whose EP group
  cannot survive a rank loss (health probes, drop from the resume proxy's
  routing set, rebuild, rejoin).
- vLLM 0.32 (upstream, no fork): worker extension
  `connex.ep.vllm_ext.ConnexEPWorker` drives vLLM's EPLB expert maps from the
  placement table through `collective_rpc`; EPLB support for OLMoE.
- SGLang 0.5.22 (upstream, no fork, no Mooncake kernels): the `connex_ep`
  `sglang.srt.plugins` entry point (`CONNEX_EP=1`) adds a control endpoint
  to TP rank 0's scheduler; commands ride SGLang's per-iteration request
  broadcast, so every TP rank installs a placement epoch into SGLang's
  `ExpertLocationMetadata` between the same two steps.
  `connex.ep.sglang_ext.SGLangEPEngine` is the controller's engine handle.
  The plugin also makes `TopK` apply the expert location dispatch on MoE
  paths that skip it (SGLang's Qwen2-MoE without an all-to-all backend sent
  every token to EP rank 0 when replicas existed). Epoch writes are ordered
  on the GPU behind the overlapped batch instead of a device sync (apply
  round trip 48 -> 23 ms, scheduler blocked 22 -> 1.7 ms), and the connex-rs
  endpoint is created at server start with registration in the background
  (attaching a controller under load no longer stalls serving for 0.3-2.3 s).
  The control endpoint binds a free port unless `CONNEX_EP_PORT` is set and
  advertises it in the log and in `$TMPDIR/connex-ep-ctl-<server port>.json`
  (`SGLangEPEngine.from_server`).
- `EPGroupSupervisor`: probe timeout and path configurable
  (`probe_timeout` / `probe_path`, `CONNEX_EP_PROBE_TIMEOUT` /
  `CONNEX_EP_PROBE_PATH`, `ep_failover.py --probe-timeout/--probe-path`);
  the default timeout is 3 s (was 1 s), long enough for SGLang's `/health`.
- `benchmarks/ep/`: load + events (`ep_bench.py`, `--engine sglang`), EP-group
  kill under load (`ep_failover.py`, `--worker-needle` for SGLang), link
  bandwidth reference (`link_bw.py`).
- `ConnexRsTransport.read_many` / `LocalTransport.read_many`: reads into
  several destination tensors in one wave.

**Tensor parallelism: a TP group is one mobile endpoint** ([`docs/tp.md`](docs/tp.md))
- PD with TP > 1 on vLLM 0.32 and SGLang 0.5.22. vLLM: decode TP rank r
  pulls its KV heads from every prefill rank that holds some of them
  (`connex.pd.kv_layout.tp_plan` / `head_read_ops`), so prefill and decode
  may use different TP sizes (KV head re-layout); the connector asks vLLM
  for the head-major `LBHNC` layout so a head range of a block is one read.
  A prefill rank read by several decode ranks frees its hold after all of
  them released it. SGLang: equal TP sizes need nothing new; different
  sizes use SGLang's staging buffer, which the `connex` backend is now
  allowed to use.
- Group-level failure: every TP rank registers as one shard of its
  instance or stage (`group_size`). The front-router fails the whole group
  when any shard misses its lease, leaves, or is reported dead
  (`report_failure`, fed by connex-rs peer-death events through
  `connex.pd.group.PeerDeathReporter`; SGLang endpoints resolved through
  their `rs=` address). Peers only see complete groups; a restarted group
  rejoins under the same identity.
- PD router: subscribes to front-router failure events and cuts a failed
  instance's in-flight streams and prefills at once (stall after killing a
  TP-2 decode rank: 4.1 s -> 0.4 s).
- Pipeline stages with TP > 1 on the external-PP fork (engine patch 16,
  `patch_external_pp_tp.py`): TP rank 0 is the stage's endpoint, steps are
  broadcast in the TP group, other ranks register liveness shards
  (`connex.pp.group.TPShardMember`), so one dead rank fails the stage over
  to another chain. `docker/launch_stage.sh` takes `TP`.
- connex-rs PD plane excludes UCX `cuda_ipc` by default
  (`CONNEX_RS_CUDA_IPC=1` restores it): a decode instance on the same host
  kept a dead prefill instance's KV memory mapped, so the prefill could not
  restart.
- `benchmarks/pd/tp_experiments.py`, `benchmarks/pp/local_pp.py`,
  `benchmarks/pp/tp_pp_experiments.py`; results in `docs/results.md`
  section 11.

## 0.1.1

**Prefill-decode disaggregation on upstream vLLM and SGLang (no fork)**
- `connex.pd`: engine-neutral KV transfer with renewable holds (the prefill
  instance keeps a request's KV under a transfer id until the decode instance
  releases it or a lease expires), pulls with one-sided reads over connex-rs
  or Mooncake, per-request failure reporting, PD pool membership in the
  front-router.
- vLLM: `ConnexConnector` (`connex.adapters.vllm.pd_connector`), a
  KVConnectorBase_V1 loaded with `kv_connector_module_path` or by name via the
  `vllm.general_plugins` entry point. A request whose decode instance dies is
  resumed on another decode instance that pulls the held prompt KV again.
- SGLang: `connex` disaggregation transfer backend (SGLang's Mooncake protocol
  over connex-rs), registered at import time by the `sglang.srt.plugins` entry
  point.
- `connex.serving.pd_router` (`connex-pd-router`): prefill then decode (vLLM,
  also with NixlConnector) or paired by bootstrap room (SGLang); elastic pools
  from URLs, files or the front-router; retries failed prefills, re-prefills
  failed hand-offs, resumes decode failures.
- Validated on vLLM 0.32.0 and SGLang 0.5.22 with Llama-3-8B on one 4-GPU A40
  host: on par with NIXL and Mooncake in steady state, no off-argmax tokens,
  every request completed under decode/prefill kills and pool scaling
  (`docs/results.md` section 7, `docs/pd-disaggregation.md`). Not validated
  across hosts, with TP > 1 or with MLA/hybrid KV.
- Resume proxy: `logprobs: 0` is passed through (it was stripped because
  `0 == False`); error events inside a 200 stream fail the attempt; token ids
  are requested with `return_token_ids` (SGLang); `Proxy.resumer_cls` and an
  abort hook for subclasses.
- Benchmarks: `benchmarks/pd/` (local deployment, load/check/score, tables).

**RL post-training: elastic weight sync (`connex.rl`)**
- `WeightPublisher` / `WeightSubscriber`: the trainer packs weights into a
  registered, double-buffered arena and publishes version `v`; engines pull
  it with one-sided connex-rs reads from the trainer or from engines that
  already hold it (tree fan-out), replace a source that dies mid-pull, and
  catch up to the latest version when they join.
- `WeightRegistry` (HTTP/JSON, soft state): members by logical id, their
  versions, holders and fan-out assignment, heartbeats and expiry.
- `RolloutPool`: a request runs only on an instance at the version it was
  admitted with; drain or abort-and-restart before an update, rolling
  updates, failed instances dropped.
- vLLM: `connex` backend for the pluggable weight-transfer API, registered
  through the `vllm.general_plugins` entry point (`connex.rl.vllm_backend`);
  SGLang: custom weight loader `connex.rl.sglang_ext.connex_load`.
- Examples `examples/rl/` (weight sync into vLLM and SGLang, a GRPO loop with
  engine churn); benchmarks `benchmarks/rl/` (vs NCCL broadcast, vs vLLM's
  NCCL backend, a receiver dying mid-broadcast); `docs/rl.md`.

**Agent session migration (`connex.agents`)**
- `SessionProxy`: session logical ids with placement and epoch, sticky
  routing, `migrate` (KV movers, re-prefill built in, then cut-over of
  in-flight generations through the resume proxy), `drain`, failover.
- Resume proxy hooks: `Proxy.pick`, `Proxy.move` (planned cut-over that is
  not a failure), `begin` / `end`.
- Benchmark `benchmarks/agents/migration_bench.py`; `docs/agent-migration.md`.

## 0.1.0

First public release of Connex, a communication library for distributed AI
infrastructure built on endpoint mobility primitives: logical endpoint ids,
leased membership, versioned routes and a step-level delivery contract that
let endpoints join, leave, fail over and migrate with traffic in flight,
so that in a deployment of many replicas (pipeline chains, prefill/decode
pools, attention/FFN workers) in-flight requests hand over across replicas on
failure or scale-down and new replicas take traffic as they join.
Multi-replica pipeline parallelism (vLLM) is the first fully integrated and
GPU-validated scenario; prefill-decode primitives are included, and engine integration for
PD and attention-FFN disaggregation is on the roadmap (see the README's
scope table and `docs/design/overview.md`).

**Documentation**
- README: logo (light/dark), badges, highlights, table of contents, and SVG
  figures in `docs/assets/` for the architecture, multi-replica handover and
  the connex-rs vs Mooncake results (chart generated from `docs/results.md`
  by `docs/assets/src/results_chart.py`).

**Packaging: PyPI distribution `connex-ai`**
- The package is distributed on PyPI as `connex-ai` (`pip install connex-ai`,
  extras `connex-ai[rs,proxy,mooncake,ucx,vllm,sglang,test,dev]`); the import
  name stays `connex`. Source checkouts install as before
  (`pip install -e ".[test]"`).

**connex-rs: its own repository, consumed as a component**
- connex-rs moved out of this tree (`native/connex-rs`) into
  https://github.com/HeterInfra/connex-rs, released as `connex-rs` on PyPI
  and crates.io. Connex depends on it through the `rs` extra
  (`connex-ai[rs]` -> `connex-rs>=0.1,<0.2`) and imports `connex_rs` only when
  that backend is used; `auto` falls back to Mooncake or ZeroMQ without it.
- Source builds and the image use the git submodule `third_party/connex-rs`
  (or `CONNEX_RS_REPO`/`CONNEX_RS_REF`); CI builds the wheel from the
  submodule and runs the backend tests. `scripts/check_release.py` skips
  submodules unless `--recurse-submodules`.

**connex-rs: Connex's own data plane, default on RDMA hosts**
- connex-rs: a Rust data plane over UCX with a Python binding
  (`connex_rs.Engine`). One-sided RMA (get/put) on registered host or GPU
  memory with GPUDirect RDMA, `put_signal` (write, then a message that
  arrives after the data), plain messages, on a dedicated progress thread
  (the GIL is released while waiting). Peers are addressed by logical id
  (`ip:port#model|stage|shard|replica`), so a stage restarted under the same
  identity rejoins without restarting its chain.
- `connex.pp` data plane selection: `CONNEX_PP_BACKEND=auto` (default:
  connex-rs when installed and an RDMA device is usable, else Mooncake,
  else ZeroMQ), `connex-rs`, `mooncake`, `zmq`. Mooncake Transfer Engine
  stays fully supported.
- Peer-failure events from the transport are the primary failure signal:
  a dead process is reported to every linked stage within milliseconds and
  fails the chain over at once; the router lease and the TCP probe remain
  for hung or partitioned peers (transport heartbeat 1 s / 3 s only raises a
  suspicion). Kill-to-resume after a stage dies drops from 2-3 s to
  0.01-0.83 s with K=4 (see `docs/results.md`); steady-state latency and
  throughput match Mooncake.
- Single-stage same-identity rejoin works (with Mooncake a re-added stage
  could break its peers).
- Image: a builder stage compiles UCX (verbs, rdmacm, CUDA) and the
  connex-rs wheel (`BUILD_CONNEX_RS`, `UCX_VERSION`, `RUST_TOOLCHAIN`);
  `pip install "connex-ai[rs]"`; CI builds the wheel and tests the Python
  backend over UCX/TCP.

**Single-box deployment**
- `docker/docker-compose.yml` runs two replicas of a 2-stage pipeline by
  default, so in-flight handover across replicas works out of the box; the
  resume proxy (`--profile proxy`) fronts both. Router ports are
  configurable (`ROUTER_PORT`, `ROUTER_EVENT_PORT`).

**Seamless in-flight handover**
- Every pipeline step carries a correlation id; sends and receives are
  idempotent and retried with adaptive timeouts, with a reply cache and a
  stale-reply filter.
- Sticky, replica-aligned chains; a request fails over only when its peer is
  confirmed dead.
- Fast handover (`CONNEXTE_FAST_HANDOVER=1`): a missed lease or a receive
  timeout triggers a TCP probe of the peer; a refused probe fails every
  affected in-flight step over at once (2-3 s from kill to next token with a
  2 s router lease).
- Re-prefill (`CONNEX_PP_REPREFILL`, `CONNEX_PP_REPREFILL_MAX`): requests
  whose KV cache was lost in a failover are recomputed by stage 0 on the new
  chain, so greedy outputs stay correct. Same-step shared prefixes are not
  mistaken for missing KV.
- Up to K pipeline steps in flight (`CONNEX_PP_INFLIGHT=K`), surviving churn;
  optional downstream CUDA graphs for decode steps.

**Engine-neutral core and adapters**
- `connex.pp`: endpoint (Mooncake TE data plane with a GPUDirect send ring,
  host buffers or ZeroMQ only), step protocol, membership, handover rules,
  `Stage0Link` / `StageWorker` drivers, `EngineHooks` contract, wire format,
  loopback test doubles.
- `connex.adapters.vllm`: the ConnexTE communicator for the vLLM fork's
  external pipeline mode; engine patches in `integrations/vllm/patches`
  (including the logprobs compile warm-up, `CONNEX_WARMUP_LOGPROBS`).
- `connex.adapters.sglang`: `pp_group` replacement (prototype, communication
  side only).
- Connex UCX data plane and communicator (`connex.ucx_transport`).

**Serving**
- Optional request retry/resume proxy (`connex.serving.proxy`) that retries
  before the first token and resumes mid-stream on another stage-0 replica.

**Control plane and mobility primitives**
- Directory / front-router with leases, health checks and membership events;
  `ElasticPeerSet`; cutover state machine; versioned route table with epochs
  and draining.
- Prefill-decode roles on logical endpoint ids (`PDRole`), role lookup and a
  KV block transfer manager (`connex.mooncake_integration`); primitives only,
  no engine integration yet.

**Deployment and tooling**
- Deployment guide (`docs/deploy.md`): CPU-only demo, one GPU box, several
  hosts with RDMA or TCP, Kubernetes.
- Container image built from public sources only (`docker/Dockerfile`,
  `make image`), models from Hugging Face or a mounted directory; stage
  entrypoint (`docker/launch_stage.sh`); single-host compose demo with
  failover and proxy profiles and a smoke test; CPU-only demo
  (`examples/cpu_demo.sh`).
- Kubernetes manifest generator (`deploy/k8s/manifests.py`) for the router,
  stages, stage-0 Services and the proxy; portable defaults (pod network,
  TCP, device-plugin GPUs, no node pinning), RDMA and host network opt-in.
- `--router-name` (several pipelines per namespace), proxy named
  `PREFIX-proxy`, per-stage port offsets on the host network, and GPU
  auto-selection that spreads stages started together on one node.
- Image build and k8s path validated end to end on GPUs (smoke, greedy
  equivalence, steady state, failover, churn with the proxy); see
  `docs/design/public-deploy-validation.md`.
- Sample synthetic traces in `benchmarks/traces/` (heavier than the traces
  behind `docs/results.md`).
- Benchmarks: control plane, elasticity, trace replay, churn, failover
  correctness, proxy overhead; synthetic trace generator.
- Release scanner (`scripts/check_release.py`) and CI workflow.
