# Collective benchmarks

`a2a_bench.py` compares the native connex-rs all-to-all (`connex.collectives`,
one engine command per collective) with a naive per-peer path on the same
engine and with `torch.distributed.all_to_all_single` (NCCL on GPUs, gloo on
the host). The `--ragged` mode uses uneven counts (the MoE dispatch shape)
and includes the count exchange in both the native and the torch path. Every
size and path is checked once against an oracle. See the script docstring
for the size and bandwidth conventions.

```bash
# GPUs, one process each
torchrun --nproc-per-node 4 benchmarks/collectives/a2a_bench.py --out results/a2a
torchrun --nproc-per-node 4 benchmarks/collectives/a2a_bench.py --ragged --out results/a2a
# host dry run
torchrun --nproc-per-node 2 benchmarks/collectives/a2a_bench.py --cpu --out /tmp/a2a
```

Needs connex-rs with collectives (`Engine.group`, connex-rs PR #8).
