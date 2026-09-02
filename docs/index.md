# rdma4py

Low-level Python bindings for high-performance RDMA and direct GPU networking.
The repository contains four independently installable packages.

## EFA

[`efa`](efa/index) provides AWS Elastic Fabric Adapter bindings for SRD,
one-sided RDMA, EFA direct-verbs metadata, and torch-friendly GPUDirect
registration.

```bash
pip install efa
```

## ibverbs

[`ibverbs`](ibverbs/index) provides general libibverbs bindings for RC, UC,
and UD transports, including queue pairs, completion queues, shared receive
queues, atomics, and GPUDirect registration.

```bash
pip install ibverbs
```

## UCX

[`ucx`](ucx/index) provides low-level UCX (UCP) bindings with transport
selection over TCP, ibverbs, EFA/SRD, and CUDA, including tag send/receive,
workers, endpoints, and memory mappings.

```bash
pip install ucx
```

The EFA, ibverbs, and ucx packages use Cython for inline provider dispatch,
release the GIL on data path operations, load native libraries at runtime,
and publish one Linux `abi3` wheel for CPython 3.9 and newer.

## NVMe/RDMA

[`nvmeof`](nvmeof/index) provides a userspace NVMe/RDMA initiator on top of
`ibverbs`, including direct data placement into registered CUDA GPU memory.

```bash
pip install nvmeof
```

```{toctree}
:maxdepth: 2
:hidden:

efa/index
ibverbs/index
nvmeof/index
ucx/index
```
