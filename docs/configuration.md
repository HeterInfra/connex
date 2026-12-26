# Configuration reference

Environment variables and flags of the Connex components. The overview is in the [README](../README.md); deployment commands are in [`deploy.md`](deploy.md).

## Request retry/resume proxy (optional)

Connex keeps the data path free of a request router: clients talk to a
stage-0 replica's OpenAI API directly. A downstream failure never loses a
request, but if a stage-0 replica itself dies (its API server goes with it),
the requests it was serving are lost. `connex/serving/proxy.py` is a thin,
optional aiohttp proxy for `/v1/completions` and `/v1/chat/completions`
(streaming and non-streaming) that hides such deaths from the client:

- **before the first token** it retries a failed request on another replica;
- **after k tokens** it resumes on another replica: it re-sends the prompt
  token ids plus the k generated token ids, lowers `max_tokens` by k, and
  splices the new stream onto the old one, so the client sees one response
  with one id and correct usage. Chat resumes from text through
  `continue_final_message`;
- a stream that goes silent for `--idle-timeout` after its first token counts
  as dead (no timer runs before the first token, so slow prefill is never
  cut). Dead replicas are found by a `/v1/models` prober and by failures of
  other requests.

```bash
pip install "connex-ai[proxy]"     # or, from a checkout: pip install -e ".[proxy]"
python -m connex.serving.proxy --port 5199 \
    --endpoints http://stage0-a:5100,http://stage0-b:5101
# or let it re-read the endpoint list:   --endpoints-file endpoints.txt
python benchmarks/proxy_overhead.py --concurrency 16    # steady-state cost, fake backend
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `0.0.0.0` / `5199` | listen address |
| `--endpoints` | empty | comma-separated stage-0 base URLs |
| `--endpoints-file` | unset | one URL per line, re-read every second |
| `--idle-timeout` | `2.5` | max gap between chunks after the first token (s) before resuming elsewhere |
| `--first-token-timeout` | none | optional hard cap on time to first token |
| `--connect-timeout` | `2.0` | backend connect timeout (s) |
| `--max-attempts` | `4` | attempts per request (first try plus retries/resumes) |
| `--blacklist-s` | `5.0` | how long a failed replica is avoided |
| `--probe-interval` | `1.0` | `/v1/models` probe period (s); `0` disables probing |
| `--no-token-ids` | off | resume completions from text instead of token ids (avoids requesting logprobs; re-tokenisation can drift at the splice) |

With greedy decoding the resumed output is identical to an uninterrupted one.
With sampling it is still a valid sample, but it follows a different random
stream. Each resume costs one extra prefill. Requests with `n>1`, `best_of`
or a batch of prompts are only retried before their first token. `GET
/proxy/stats` reports resumes, retries and failures. Design notes:
[`docs/design/request-resume-proxy.md`](design/request-resume-proxy.md).

## Variables by component

### Stage entrypoint (`docker/launch_stage.sh`)

| Variable | Default | Meaning |
|---|---|---|
| `STAGE`, `NUM_STAGES` | required | stage index and pipeline depth |
| `ROUTER_ADDR` | required | front-router API `HOST:PORT` |
| `BACKEND` | `connexte` | `connexte` (Mooncake TE) or `connex` (UCX) |
| `REPLICA` | `0` | replica index of this stage |
| `MODEL_PATH` / `MODEL_NAME` | `/model` / `connex-model` | model directory or Hugging Face id (`HF_TOKEN` for gated models), and served name |
| `NUM_LAYERS` / `LAYER_RANGE` | `32` / even split | layer assignment (`lo-hi`) |
| `API_PORT` | `5100+REPLICA` | stage 0: OpenAI API port; stages 1+: metrics port |
| `BASE_PORT` | `25500+10*REPLICA` | Connex pipeline port |
| `HOST_IP` | first `hostname -I` | address advertised to peers; also sets `VLLM_HOST_IP`, `MOONCAKE_LOCAL_IP`, `MC_TCP_BIND_ADDRESS` |
| `GPU_SELECT` | `none` if `CUDA_VISIBLE_DEVICES` set, else `auto` | `none`, `auto` (most free memory), `nic-local` (prefer GPUs near NIC0) |
| `MIN_FREE_MIB`, `PREFERRED_GPU`, `PREFERRED_GPU_WAIT_S` | `30000`, unset, `120` | GPU selection tuning |
| `GPU_MEM_UTIL` | `0.6` | `--gpu-memory-utilization` |
| `EXTRA_ARGS` | empty | extra vLLM server arguments |
| `PP_ENGINE` / `CONNEX_PP_ENGINE` | `CONNEX_PP_ENGINE` baked into the image at build (`PP_ENGINE` build arg), else `upstream` | `upstream` (vLLM plugin `connex.adapters.vllm.pp`) or `fork` (legacy external-PP fork) |
| `CONNEX_PP_SECRET` / `CONNEX_PP_SECRET_FILE` | unset | upstream: shared key (>= 16 bytes, same on every stage) that authenticates the pickled control frames between stages, or a file holding it; without one (and without `CONNEX_PP_AUTH=off`) a stage refuses to start |
| `CONNEX_PP_SECRET_PATH` | unset | upstream, no secret given: the first stage generates a key at this path (a volume the stages share) and exports it as `CONNEX_PP_SECRET_FILE`; `docker/docker-compose.yml` sets it |
| `CONNEX_PP_AUTH` | `on` | `off` sends control frames unauthenticated (plain pickle; trusted test networks only) |
| `CONNEX_IMAGE` | `connex-vllm:dev` | image tag used by the `docker/*.yml` compose files (compose variable, not read by the entrypoint) |

The entrypoint also prepends the pip CUDA runtime (`nvidia/cuda_runtime/lib`)
to `LD_LIBRARY_PATH`; some base images do not have it on the search path and
the fork's extensions fail to load `libcudart`.

### Front-router and control plane

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_HEARTBEAT_TIMEOUT_S` | `3` | router: route lease; a stage without heartbeat is marked unhealthy |
| `CONNEX_UNHEALTHY_GRACE_S` | `10` | router: keep unhealthy routes this long before removal |
| `CONNEX_HEALTH_CHECK_INTERVAL_S` | `min(5, timeout/4)` | router: health sweep period |
| `CONNEX_HEARTBEAT_INTERVAL_S` | `1` | client heartbeat period (at most a third of the router lease; 0.5 with a 2 s lease) |
| `CONNEX_EPC_API_TIMEOUT_MS` | `5000` | client API request timeout |
| `CONNEX_EPC_HEARTBEAT_TIMEOUT_MS` | `0` (= API timeout) | client heartbeat request timeout |
| `CONNEXTE_FRONT_ROUTER_API`, `CONNEXTE_FRONT_ROUTER_EVENTS` | derived from `--pipeline-front-router-addr` | explicit router API / event addresses (`FRONT_ROUTER_API`/`FRONT_ROUTER_EVENTS` also accepted) |
| `PIPELINE_STAGE_IDX`, `PIPELINE_REPLICA_IDX`, `SERVED_MODEL_NAME` | set by the entrypoint | stage identity used for registration |
| `CONNEX_PP_TP_SIZE` | `1`; the TP patch sets it to the stage's TP size | a ConnexTE stage endpoint registers as shard 0 of a group of this size; the other TP ranks register for liveness, so one dead rank fails the stage |
| `CONNEX_SESSION_ADMIN_TOKEN` | unset (loopback only) | session router (`connex.agents.session`): bearer token for `POST /sessions/{sid}/migrate` and `/sessions/drain` from non-loopback clients (`--admin-token` overrides) |

### ConnexTE data plane (`connex.pp`, used by `connexte_communicator.py`)

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_PP_BACKEND` | `auto` | data plane: `auto` (connex-rs, `pip install "connex-ai[rs]"`, if installed and an RDMA device exists, else Mooncake, else ZeroMQ), `connex-rs`, `mooncake`, `zmq` |
| `CONNEX_RS_LOCAL_IP` | `MOONCAKE_LOCAL_IP` / `CONNEX_HOST_IP` / `VLLM_HOST_IP` | address connex-rs listens on and advertises |
| `CONNEX_RS_PORT` / `CONNEX_RS_BASE_PORT` | unset / `MOONCAKE_BASE_PORT` + 1000 if set, else `51000 + 100*REPLICA` | fixed listen port, or base + stage index (fixed so a restarted stage keeps its URL) |
| `CONNEX_RS_NET_DEVICES` | `auto` | sets `UCX_NET_DEVICES` when that is unset; `auto` = the RDMA device whose IPoIB interface carries the local IP, plus that interface |
| `CONNEX_RS_HEARTBEAT_MS` / `CONNEX_RS_HEARTBEAT_TIMEOUT_MS` | `1000` / `3000` | transport heartbeat on the progress thread (hung/unreachable peers become suspects); timeouts below 1 s are raised to 1 s |
| `CONNEX_RS_SPIN_US` | `500` | progress thread busy-polls this long after activity before sleeping |
| `CONNEX_RS_REMOTE_FAILOVER_DELAY_S` | `0.05` | stage-0 grace after a transport-reported death farther down the chain |
| `CONNEX_RS_STATS_S` | `60` | log engine counters (endpoints, regions, fds, RSS) this often; `0` = off |
| `CONNEX_RS_DEBUG` | unset | print every connex-rs event and failed transfer |
| `MOONCAKE_METADATA_SERVER` | unset (falls back to ZeroMQ) | `P2PHANDSHAKE` or the etcd/redis address |
| `MOONCAKE_METADATA_BACKEND` | unset | `etcd` or `redis` when not P2P |
| `MOONCAKE_PROTOCOL` | `tcp` | `tcp` or `rdma` |
| `MOONCAKE_DEVICE_NAME` | empty (auto) | RDMA device(s) |
| `MOONCAKE_BASE_PORT` | `50000` | local TE port base (+stage index) |
| `MOONCAKE_LOCAL_IP` | `VLLM_HOST_IP` | address of the local TE segment |
| `MC_TCP_BIND_ADDRESS` | Mooncake default (first NIC) | handshake RPC bind address; set when the host has several NICs |
| `MC_METADATA_CLUSTER_ID` | Mooncake default | key prefix to share one etcd between deployments |
| `CONNEXTE_SEND_TIMEOUT_MS` / `CONNEXTE_RECV_TIMEOUT_MS` | `5000` / `8000` | base timeouts (adaptive on top) |
| `CONNEXTE_SEND_RETRIES` / `CONNEXTE_RECV_RETRIES` | `3` / `3` | retry budgets; use ~15 recv retries so a K=1 loop outlasts lease-based failover |
| `CONNEXTE_FAST_HANDOVER` | `1` | on a missed lease or a receive timeout, probe the peer (TCP connect) and fail over at once if it refuses; stage 0 re-sends every in-flight step sent on the dead chain at once. `0` waits for router deregistration and per-step timeouts |
| `CONNEXTE_PROBE_TIMEOUT_S` | `0.5` | timeout of that TCP probe |
| `CONNEXTE_REMOTE_FAILOVER_DELAY_S` | `0.2` | grace before stage 0 re-sends after a death farther down the chain |
| `CONNEXTE_GDR` | `1` | GPUDirect path (register GPU buffers with the TE) |
| `CONNEXTE_GDR_HOST` | `0` | stage through pinned host buffers instead |
| `CONNEXTE_GDR_SEND_MB` / `CONNEXTE_GDR_RECV_MB` | `512` / `256` | registered buffer sizes |
| `CONNEXTE_GDR_RECV_SLOTS` | `0` (auto) | receive slots |
| `CONNEXTE_GDR_ACK` / `CONNEXTE_GDR_ACK_TIMEOUT_S` / `CONNEXTE_GDR_HOLD_S` | `1` / `10.0` / `1.0` | slot reuse acknowledgements (hold time in no-ack mode) |
| `CONNEXTE_GDR_WIRE` | `2` | wire format version |
| `CONNEXTE_ASYNC_SEND` | `1` | send on a background thread |
| `CONNEXTE_STALE_DROP` | `1` | drop replies to steps that were already retried elsewhere |
| `CONNEXTE_ROUTE_REFRESH_ALWAYS` | `0` | refresh routes before every send (debug) |
| `CONNEXTE_SWITCH_INTERVAL_S` | `0.0002` | GIL switch interval while the loop runs |
| `CONNEXTE_PROFILE` / `CONNEXTE_PROFILE_EVERY` | `0` / `64` | per-phase timing logs |
| `CONNEXTE_TRACE` | empty | directory for per-step send/recv traces |
| `CONNEX_PP_ZMQ_RAW` | `1` | ZeroMQ fallback sends tensors as raw bytes; `0` sends `torch.save` blobs (older wire format, ~30x slower for small tensors) |
| `CONNEX_ROUTER_PORT` | `5550 + stage` | SGLang adapter (`connex.adapters.sglang.setup`): local port of the stage's ConnexTE endpoint |

### vLLM plugin stages (`connex.adapters.vllm.pp`, upstream path)

`integrations/vllm/README.md` explains the port layout and the failover
behaviour these tune.

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_PP_STAGES` | required on stage 0 | JSON list, one entry per downstream stage, of its replicas' control addresses `ip:port` (list position = replica index) |
| `CONNEX_PP_STAGE_NAMES` | unset; `launch_stage.sh` sets it to the unresolved `PP_STAGES` | host names of the same replicas, so stage 0 re-resolves a recreated pod at its new address |
| `CONNEX_PP_REPLICA` | `0` | this instance's replica index (stage 0: preferred replica of each stage) |
| `CONNEX_PP_PORT_BASE` | `47000` | port layout base: control = base + 1000·stage + 16·replica, data of TP rank r = control + 1 + r |
| `CONNEX_PP_DATA_PORT` | `0` (ephemeral) | data port of the stage's TP rank 0 (rank r: + r) |
| `CONNEX_PP_MODEL_ID` | `cxpp` | model id in the connex-rs endpoint ids; must match on every stage |
| `CONNEX_PP_STATE_DIR` | `/dev/shm` | where a stage server keeps the stage-0 URLs it re-announces itself to after a restart |
| `CONNEX_PP_GPU_DIR` | `/dev/shm` | where endpoints publish their GPU identity to decide whether same-host CUDA IPC works (also used by `connex.rl`) |
| `CONNEX_PP_RING_MB` | `max(64, (PP+1) × largest step)` MiB, where a step is max-batched tokens × hidden size × 2 (hidden + residual) × dtype size | registered GPU buffer per direction for RDMA; the chosen size is logged at startup, and `connex_pp_stats()` reports `send_ring_full_waits`/`recv_ring_full_waits` and the seconds spent waiting (an undersized ring shows up there, an oversized one as fewer KV blocks) |
| `CONNEX_PP_IPC_SLOT_MB` | `0` | lower bound on the per-step slot size used for the ring and CUDA IPC slots |
| `CONNEX_PP_CHAN_RESERVE_MB` | number of rings × IPC slots × slot size (2 rings on a middle stage, 1 on the first and last) | GPU memory held for push-channel rings until the first one is created; `0` = none |
| `CONNEX_PP_PROFILE_HOLD` | `1` | hold the link's ring memory while vLLM profiles, so the KV cache is sized around it; `0` = off |
| `CONNEX_PP_CUDA_IPC` | `1` | same-host stage pairs over CUDA IPC (`0`: RDMA loopback) |
| `CONNEX_PP_RDMA_PUSH` | `1` | between hosts, the sender's NIC writes the receiver's ring and flag (needs connex-rs >= 0.1.5); `0`: one-sided reads, the receiver waits on the CPU |
| `CONNEX_PP_REQUIRE_GDR` | `1` | hidden states between hosts need GPUDirect RDMA (`nvidia_peermem`); without it the first such transfer stops the process. `0` skips the check |
| `CONNEX_PP_PUSH_MARGIN` | `8` | sampled tokens from a new (epoch, sender) use the push channel from this many steps on |
| `CONNEX_PP_TP_ENDPOINTS` | `1` | with TP > 1, one endpoint per TP rank (`0`: TP rank 0 receives and broadcasts over the TP group) |
| `CONNEX_PP_SAMPLED_NCCL` | unset | in-process mode only: `1` broadcasts sampled tokens with vLLM's NCCL sibling group instead of the Connex link |
| `CONNEX_PP_XHOST_STREAM_WAIT` | `0` | between hosts, for messages not on a push channel: let streams wait for data a Python thread releases (can deadlock against GIL-holding device syncs) |
| `CONNEX_PP_WARM_SPARES` | `1` | connect to spare replicas and open their push channels ahead of a failover |
| `CONNEX_PP_WARM_TOPP` | `1` | the last stage compiles the top-k/top-p sampling kernels at start |
| `CONNEX_PP_ASYNC_CTRL` | `1` | stage 0 queues EXEC/SAMPLE control messages and sends them from one thread per downstream replica; `0` sends inline (debugging) |
| `CONNEX_PP_CTL_QUEUE` | `64` | control messages queued per replica before the engine thread waits |
| `CONNEX_PP_CONNECT_TIMEOUT_S` | `600` | stage 0 start-up: give up if some stage has no live replica after this long |
| `CONNEX_PP_SETTLE_S` / `CONNEX_PP_SETTLE_GRACE_S` | `10` / `1` | stage 0 start-up: wait at most this long for every replica to answer, and only the grace once every stage has a live one, so the preferred replica is used |
| `CONNEX_PP_STEP_TIMEOUT_S` | `60` | backstop for a step without reply: ping, then fail over the stage that does not answer, else the first one behind on the step |
| `CONNEX_PP_STEP_TIMEOUT_MIN_S` | `10` | once 32 steps came back, the step timeout becomes max(this, 20 × the slowest of the last 512 comparable steps), capped at `CONNEX_PP_STEP_TIMEOUT_S` |
| `CONNEX_PP_REPLACE_TIMEOUT_S` | `120` | how long stage 0 waits for a live replacement replica |
| `CONNEX_PP_READ_TIMEOUT_MS` | `10000` | timeout of one RDMA read of hidden states |
| `CONNEX_PP_CHAIN_ARM_TIMEOUT_MS` | `60000` | a push whose doorbell (the sender's own stream) does not ring in this long fails (hung GPU) |
| `CONNEX_PP_RING_TIMEOUT_S` | `60` | waiting this long for space in the send ring raises |
| `CONNEX_PP_RECV_TIMEOUT_S` | `300` | a CPU-side receive whose bytes have not arrived in this long stops the process (longer than step timeout + replacement wait, which release it first) |
| `CONNEX_PP_SAMPLED_TIMEOUT_S` | `60` | a sampled-token receive released by a host thread that gets no bytes in this long stops the process |
| `CONNEX_PP_SWITCH_INTERVAL_US` | `0` (Python default, 5 ms) | process-wide GIL switch interval set when the link starts (shortens the hand-over to its send/receive threads) |
| `CONNEX_PP_TRACE` / `CONNEX_PP_TRACE_DIR` | `0` / `/dev/shm` | per-step timestamps to `cxtrace-<pid>.txt` in that directory (`benchmarks/pp_upstream/trace_steps.py` merges them) |
| `CONNEX_PP_TRACE_SYNC` | `0` | with tracing, synchronize after each step's calls to stamp when its GPU work ends (slows steps; diagnosis only) |

`CONNEX_PP_STAGE_READY` is not a variable: a downstream stage prints a line
starting with it once it serves (`benchmarks/k8s/wait_ready.sh` waits for it).

### PD KV transfer (`connex.pd`, vLLM connector and SGLang backend)

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_PD_BACKEND` | `auto` | KV data plane: `auto` (connex-rs if installed and an RDMA device exists, else Mooncake), `connex-rs`, `mooncake`, `loopback` (tests) |
| `CONNEX_PD_HOST_STAGING` | `auto` | `auto`: stage KV through a pinned host mirror when the host has no GPUDirect RDMA driver (`nvidia_peermem`) or the plane refuses GPU memory; `1`: always; `0`: never (fail instead). Costs one PCIe copy per side and pinned host memory the size of the registered KV cache |
| `CONNEX_RS_NET_DEVICES` | `auto` | as above (`UCX_NET_DEVICES` for the KV plane) |
| `CONNEX_RS_CUDA_IPC` | `0` | allow UCX CUDA IPC between instances on one host (off: a reader's mapping keeps a dead peer's GPU memory allocated) |
| `CONNEX_RS_BATCH` | `1` | post a whole batch of KV reads in one connex-rs call (>= 0.1.7); `0` = one call per read |
| `CONNEX_PD_STAGING_VECTOR` | `1` | host staging gathers byte ranges with one vectorized copy; `0` = one copy per range |
| `CONNEX_PD_STAGING_CHUNK_MB` | `64` | device scratch one staging gather may use (bounds the extra GPU memory) |
| `CONNEX_PD_FRONT_ROUTER` / `CONNEX_PD_HTTP_URL` | unset | SGLang backend: front-router address and this instance's HTTP URL; with both set the instance registers in the PD pools |
| `CONNEX_PD_REPLICA` | `0` | SGLang backend: replica index in the PD pool |
| `CONNEX_PD_MODEL` | `default` | SGLang backend: model name the instance registers under |
| `CONNEX_PD_BOOTSTRAP` | unset | SGLang backend, prefill: `host:port` advertised as the KV address |
| `CONNEX_PD_ADMIN_TOKEN` | unset (loopback only) | PD router (`connex.serving.pd_router`): bearer token for pool admin from non-loopback clients |
| `CONNEX_PD_INJECT_PULL_DELAY_S` | `0` | testing only: delay before each KV pull, to kill a prefill instance mid-transfer |

### RL weight sync (`connex.rl`)

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_RL_TRANSPORT` | `connex-rs` | data plane: `connex-rs` (RDMA/GPUDirect) or `local` (in-process, tests) |
| `CONNEX_RL_ARENA` | `device` | where a subscriber keeps the pulled copy: `device` (GPU) or `host` (pinned host memory, no second full copy in GPU memory) |
| `CONNEX_RL_RELAY` | `1` | serve a finished copy to later pullers; `0` frees the arena after apply |
| `CONNEX_RL_CHAIN` | `1` | registry side: readers that start together form a chain, each reading chunks from a reader still receiving, so the trainer sends the model once; `0`: every reader reads a full copy (the trainer or a finished peer) |
| `CONNEX_RL_CHAIN_STALL_S` | `30` | a reader drops a still-receiving upstream that made no progress for this long and continues elsewhere |
| `CONNEX_RL_CUDA_IPC` | `1` | when source and reader share a host and their GPUs can peer, copy GPU to GPU through a CUDA IPC handle instead of reading over the NIC. The mapping is closed right after each pull, so a dead source's memory is not kept alive; any IPC failure falls back to the RDMA read of the same source. `0`: always RDMA. Host arenas always use RDMA |
| `CONNEX_ADVERTISE_IP` | first `ib*` IPv4 address, else the host name's address | address peers connect to for weight reads |
| `CONNEX_TP_RANK` | current CUDA device index (`0` without CUDA) | SGLang loader: TP rank used in the subscriber's member name and endpoint id |
| `CONNEX_RL_DEVICE` | unset (current CUDA device, else CPU) | testing only: force the device weights are loaded to |

### Expert parallelism (`connex.ep`, vLLM and SGLang plugins)

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_EP` | unset | `1` enables the `connex_ep` plugin in vLLM / SGLang |
| `CONNEX_EP_TRANSPORT` | `connex-rs` | SGLang: transport created when the scheduler starts; `none` skips it |
| `CONNEX_EP_HOST` / `CONNEX_EP_PORT` | `127.0.0.1` / `0` (any free port) | SGLang: control endpoint of TP rank 0 |
| `CONNEX_EP_CTL_FILE` | `$TMPDIR/connex-ep-ctl-<server port>.json` | where TP rank 0 advertises that endpoint |
| `CONNEX_EP_IPC` | `1` | experts move between ranks of one host over CUDA IPC; `0`: over the transport (RDMA loopback) |
| `CONNEX_EP_APPLY_SYNC` | `0` | `1`: apply map writes with a blocking device synchronize instead of stream ordering |
| `CONNEX_EP_PROBE_TIMEOUT` / `CONNEX_EP_PROBE_PATH` | `3` / `/health` | group health probe of each instance |

### Engine patches (`integrations/vllm/patches`, applied at image build)

| Variable | Default | Meaning |
|---|---|---|
| `CONNEX_PP_INFLIGHT` | `1` | K pipeline steps in flight (set the same K on every stage); K = number of stages fills the pipeline |
| `CONNEX_PP_OVERLAP` | `0` | overlap stage-0 scheduling with in-flight steps (K>1) |
| `CONNEX_PP_DOWNSTREAM_GRAPHS` | `0` | replay CUDA graphs for decode steps on stages 1+ |
| `CONNEX_PP_REPREFILL` | `1` | stage 0 re-prefills requests whose downstream KV was lost in a failover (reported as `cx_missing`), so their output stays correct |
| `CONNEX_PP_REPREFILL_MAX` | `8` | re-prefills allowed per request; past it the request is aborted with an error |
| `CONNEX_WARMUP_LOGPROBS` | `1` | compile vLLM's logprobs op during engine warm-up instead of on the first logprobs request (~8.7 s of startup instead of a ~9 s first-request stall) |
| `CONNEX_PP_STEP_BUDGET_S` | `60` | give up on a step after this long (stage 0) |
| `CONNEX_PP_REQ_TTL_S` | `120` | downstream block-allocator TTL for idle requests |
| `CONNEX_PP_SEND_FINISHED` / `CONNEX_PP_FINISHED_REPEAT` | `1` / `2` | piggyback finished request ids downstream, and how often |
| `CONNEX_PP_HOST_LOGITS_IDX` | `1` | compute logits indices on the host |
| `CONNEX_PP_FIX_MIXED_PREFILL` | `1` | mixed prefill/decode seq_lens fix |
| `CONNEX_PP_VERIFY_SEQLENS` | `0` | debug check of host-built metadata |
| `CONNEX_PP_PROFILE` | `0` | stage-0 phase profile and microbatch histogram |
| `CONNEX_PP_TP_PROFILE` | `0` | log TP-rank receive/broadcast timing every 200 steps |
| `CONNEX_PP_SKIP_PATCHES` | empty | comma-separated patch files for `apply_all.py` to skip |
| `VLLM_EXTERNAL_PP_DEBUG` | unset | verbose external-PP logging |

## Benchmarks

| Tool | Measures |
|---|---|
| `benchmarks/control_plane_bench.py` | route update / lookup / notification latency at N endpoints |
| `benchmarks/k8s/gen_trace.py` + `trace_load.py` + `run_trace.sh` | open-loop trace replay, goodput (all tokens within the timeout) |
| `benchmarks/k8s/churn.py`, `run_churn.sh`, `churn_matrix.sh` | trace replay while replica 1 goes down/up (`soft` deregistration or `hard` kill); `PROXY=local` routes the load through the resume proxy |
| `benchmarks/proxy_overhead.py` | per-chunk cost of the resume proxy (CPU, fake backend) |
| `benchmarks/k8s/closed_loop.py` | closed-loop throughput |
| `benchmarks/k8s/failover_correctness.py` | greedy-output correctness across a downstream kill |
| `benchmarks/k8s/hop_profile.py` | per-hop communication cost per decode step |
| `benchmarks/pd/local_pd.py`, `tp_experiments.py` | PD deployments (one host, or several with `--hosts`), steady state, correctness, kills, pool scaling (`scale`); `CONNEX_PD_PORT_OFFSET` shifts every port so two deployments can share hosts |

None of them has a built-in address; pass endpoints with flags or
`CONNEX_API_URL`, `CONNEX_R0_URL`/`CONNEX_R1_URL`, `CONNEX_STAGE_HOSTS`,
`CONNEX_NAMESPACE`. Example on the compose demo:

```bash
python benchmarks/k8s/gen_trace.py --qps 4 --duration 120 --out traces/gamma_qps4.0.csv
python benchmarks/k8s/trace_load.py --trace traces/gamma_qps4.0.csv \
    --endpoints http://127.0.0.1:8000 --model connex-demo --out run.json
python benchmarks/k8s/closed_loop.py --url http://127.0.0.1:8000 --model connex-demo --clients 32
python benchmarks/control_plane_bench.py --backend connex --endpoints 2000
```

