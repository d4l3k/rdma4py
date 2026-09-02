# ucx — low-level Python bindings for UCX (UCP)

Thin, explicit Cython bindings over UCX's `libucp`/`libucs`, mirroring the
[`ibverbs`](../ibverbs/README.md) and [`efa`](../efa/README.md) packages: one
Python object per native resource, idempotent `close()`, context-manager
support, and parent lifetime retention. Transport choice (TCP, ibverbs,
EFA/SRD, CUDA) is configuration (`TLS`, `NET_DEVICES`), not separate classes.

Requires UCX **1.23+** at build and runtime (CUDA-enabled build for GPU
memory, EFA-enabled build for SRD).

```bash
pip install ./ucx
```

Quickstart (tag send/recv between two workers in one process):

```python
import ucx as u

print(u.get_version())  # e.g. (1, 23, 0, '1.23.0')

cfg = u.Config({"TLS": "tcp", "TCP_AF_PRIO": "inet6"})
ctx = u.Context(u.Feature.TAG, config=cfg)
w1 = ctx.create_worker()
w2 = ctx.create_worker()
ep = w1.connect(w2.address())

buf = bytearray(64)
r = u.tag_recv_buf(w2, buf, tag=1)
u.tag_send_buf(ep, b"hello", tag=1).wait([w1, w2])
r.wait([w1, w2])
print(bytes(buf[:r.length]))
```

Feature table:

| Area | Entry point | Notes |
|---|---|---|
| Version | `get_version()` | `(major, minor, release, string)`; no context needed |
| Config | `Config`, `Config.modify()` | `TLS`, `NET_DEVICES`, `TCP_AF_PRIO`, … |
| Context | `Context(features, config)` | `TAG`, `RMA`, `AMO32/64`, `WAKEUP`, `STREAM`, `AM` |
| Worker | `Context.create_worker()` | `address()`, `progress()`, `wait()`, `arm()` |
| Endpoint | `Worker.connect()` | worker-address or socket-address connect |
| Memory | `Context.mem_map()` | host or `CUDA` memtype; `query()` for attr |
| Tag ops | `tag_send_nbx` / `tag_recv_nbx` | take `(addr, length)` + `owner`; always return `Request` |
| Blocking | `Endpoint.tag_send`, `Worker.tag_recv` | `(addr, length)` variants driving progress with timeout |
| Buffers | `buf_addr_len`, `tag_send_buf`, `tag_recv_buf` | duck-typed `bytes`/`bytearray`/`memoryview`/numpy/torch |
| Status | `UcxError`, `status_string()` | `ucs_status_t` code + message |
| CUDA | `ucx.cuda` | duck-typed `device_addr_len()`; no torch import |
| Helpers | `ucx.helpers` | `select_tls()`, IPv6 utilities, `connect_pair()` |

The compiled paths live in `ucx._ucx`; enums in `ucx.enums`; transport
selection and test helpers in `ucx.helpers`. `ucx.cuda` is intentionally not
imported by `ucx/__init__.py` so plain `import ucx` never touches libcuda.
