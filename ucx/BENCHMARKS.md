# UCX benchmarks

Measured on 2026-09-02 on `devgpu001` (8x NVIDIA H100 80GB HBM3, Intel Xeon
Platinum 8480C). All transfers are intra-host between two workers/endpoints in
one process. UCX here is built without CUDA support, so GPU tensors move
through pinned host staging (see `benchmarks/cuda_stage_bw.py`).

## Topology

GPUs 0 and 1 were used for the tensor benchmarks. The host exposes twelve
mlx5 HCAs; the TCP benchmarks pin workers to `beth3` (mlx5_0, 400 Gb/s) and
`beth2` (mlx5_6, 400 Gb/s). NIC interfaces carry no IP addresses, so TCP
connections resolve over loopback even when workers are pinned to NIC
devices. `rc_verbs` cells are unreachable port-to-port on this host
(`Destination is unreachable`), so no ibverbs transport numbers are reported.

| Component | Version / configuration |
|---|---|
| GPUs | 8x NVIDIA H100 80GB HBM3 |
| GPU driver | 580.82.07 |
| HCAs | 12x ConnectX-7 (mlx5_0 400 Gb/s, mlx5_1 200 Gb/s, rest Active) |
| Kernel | Linux 6.16.1 |
| libucx | 1.19.1 (verbs+mlx5, TCP; built without CUDA, gdrcopy) |
| Python | 3.9.25 (host benchmarks), 3.13 (CUDA-tensor benchmarks) |
| torch / CUDA | torch 2.14.0+cu130 / CUDA 13.0 |
| Source revision | `74c34eb` |

## Method

- Tag send/recv (`TLS=tcp`), one worker pair in a single process.
- Latency (`benchmarks/tag_lat.py`): post one send, time until the matching
  receive completes; no pipelining. Best (min) and median of 1000 iterations
  after 100 warmup, IPv6 loopback.
- Host bandwidth (`benchmarks/tag_bw.py`): pipelined sends at fixed depth;
  useful payload bytes over host wall time, decimal GB/s. 200 iterations
  (50 for >= 4 MiB) after warmup.
- Cross-NIC matrix (`benchmarks/cross_nic_gpu.py`): one send/recv round trip
  per iteration at 1 MiB, 50 iterations after 5 warmup.
- CUDA-tensor bandwidth (`benchmarks/cuda_stage_bw.py`): `torch.uint8`
  tensors on `cuda:0`/`cuda:1` staged through pinned host tensors
  (`D2H copy -> tag send -> tag recv -> H2D copy`); end-to-end
  tensor-to-tensor goodput. 50 iterations (20 for >= 4 MiB) after warmup.

## Results

### Loopback latency (1 worker pair, depth 1, `TLS=tcp`)

| Message size | min latency (us) | median latency (us) |
|---:|---:|---:|
| 8 B | 13.555 | 14.687 |
| 64 B | 13.429 | 14.245 |
| 1 KiB | 13.449 | 14.324 |
| 4 KiB | 14.008 | 21.604 |
| 16 KiB | 14.743 | 15.529 |
| 64 KiB | 24.166 | 25.093 |
| 256 KiB | 74.995 | 77.539 |
| 1 MiB | 191.560 | 200.567 |
| 4 MiB | 778.033 | 792.466 |

Small-message latency is flat at ~13.5 us: the TCP/loopback stack and Python
posting overhead dominate below 16 KiB.

### Host bandwidth (pipelined, depth 8, `TLS=tcp`, loopback)

| Message size | Bandwidth (GB/s) |
|---:|---:|
| 4 KiB | 0.260 |
| 16 KiB | 0.852 |
| 64 KiB | 2.133 |
| 256 KiB | 3.389 |
| 1 MiB | 4.910 |
| 4 MiB | **4.965** |
| 16 MiB | 4.378 |

### Depth tuning (1 MiB, loopback)

Depth 4 is the peak; deeper pipelines add no throughput.

| Depth | 1 MiB bandwidth (GB/s) |
|---:|---:|
| 1 | 4.783 |
| 4 | **5.021** |
| 8 | 4.910 |
| 16 | 4.882 |
| 32 | 4.767 |

### Cross-NIC matrix (1 MiB, sequential round trips, `TLS=tcp`)

Pinning to NIC devices does not change the path (no IPs on the interfaces),
but the `beth3 -> beth2` pair recorded the fastest cell.

| dev0 | dev1 | Per-message latency (us) | Bandwidth (GB/s) |
|---|---|---:|---:|
| beth3 | beth3 | 214.09 | 4.898 |
| beth3 | beth2 | 201.83 | **5.195** |
| beth2 | beth3 | 204.40 | 5.130 |
| beth2 | beth2 | 212.44 | 4.936 |

Peak host-to-host goodput is **5.195 GB/s** (41.6 Gb/s) — the TCP loopback
ceiling on this host, not the wire rate.

### torch CUDA-tensor bandwidth (host-staged, `TLS=tcp`, loopback)

| Message size | Tensor-to-tensor (GB/s) |
|---:|---:|
| 64 KiB | 1.281 |
| 256 KiB | 2.576 |
| 1 MiB | 3.588 |
| 4 MiB | 4.005 |
| 16 MiB | **4.250** |

Pinning to `beth3 -> beth2` gives 3.927 GB/s at 1 MiB but 3.882 GB/s at
16 MiB, within noise of loopback. The memcpy-only baseline (D2H+H2D with no
network) is 15.7 GB/s at 1 MiB and 26.1 GB/s at 16 MiB, so staged tensor
transfers are network-bound: staging costs ~15% at 16 MiB versus raw host
bandwidth. A UCX built with CUDA support (or GPUDirect RDMA via `ibverbs`)
would remove the staging copies.

## Reproduce

Host benchmarks run from the repository root in the project venv:

```bash
.venv/bin/python ucx/benchmarks/tag_lat.py \
  --sizes 8,64,1024,4096,16384,65536,262144,1048576,4194304 \
  --iters 1000 --warmup 100
.venv/bin/python ucx/benchmarks/tag_bw.py --size $((4<<20)) --iters 50 --depth 4
.venv/bin/python ucx/benchmarks/cross_nic_gpu.py \
  --tls tcp --devices beth3,beth2 --size $((1<<20)) --iters 50
```

The tensor benchmark needs torch with CUDA (the project venv's Python 3.9
predates torch cu130 wheels, so a separate Python 3.13 venv was used here):

```bash
uv venv --python 3.13 /tmp/ucx_cuda_bench/.venv
uv pip install --python /tmp/ucx_cuda_bench/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu130 torch
PYTHONPATH=ucx/src /tmp/ucx_cuda_bench/.venv/bin/python \
  ucx/benchmarks/cuda_stage_bw.py --size $((16<<20)) --iters 20
```
