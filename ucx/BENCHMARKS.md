# UCX benchmarks

All benchmarks run tag send/recv over IPv6 loopback (`::1`, `TLS=tcp`) unless
a NIC/GPU matrix is requested. They report the best of N iterations after
warmup and print a one-line summary plus an optional JSON row.

## Loopback latency (`benchmarks/tag_lat.py`)

1 worker pair, depth 1, sizes 8 B – 1 MiB:

```bash
../.venv/bin/python ucx/benchmarks/tag_lat.py --sizes 8,64,4096,65536 --iters 1000
```

## Loopback bandwidth (`benchmarks/tag_bw.py`)

Pipelined depth 8, sizes 4 KiB – 16 MiB:

```bash
../.venv/bin/python ucx/benchmarks/tag_bw.py --size $((4<<20)) --iters 200
```

## Cross-NIC / cross-GPU matrix (`benchmarks/cross_nic_gpu.py`)

Binds each endpoint's worker near a NIC (`NET_DEVICES`) and optionally stages
through a CUDA device buffer. Skips pairs whose NICs are not mutually
routable, and GPU stages when no CUDA device or no `cuda_copy` transport is
present:

```bash
../.venv/bin/python ucx/benchmarks/cross_nic_gpu.py --size $((1<<20)) --tls rc_x,tcp
../.venv/bin/python ucx/benchmarks/cross_nic_gpu.py --gpu-pairs 0:1,2:3
```

Tune `TLS` for maximum performance: prefer `rc_x,dc_x` on mlx5, `cuda_copy`
and `gdr_copy` for GPU stages, `tcp` for the IPv6 baseline. Set
`UCX_NET_DEVICES` to pin a NIC (e.g. `UCX_NET_DEVICES=mlx5_0:1`).
