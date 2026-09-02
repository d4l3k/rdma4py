# ucx examples and best practices

These examples show the operations a transfer layer normally manages: context
setup with pinned transports, worker-address exchange, CUDA ordering, and
teardown. The snippets focus on the data path; production code should also
add timeouts and propagate failures through its control plane.

## IPv6 loopback pair

```python
import ucx as u
import ucx.helpers as helpers

with helpers.loopback_config() as cfg:
    with u.Context(int(u.Feature.TAG), config=cfg) as ctx:
        w1, w2, ep12, ep21 = helpers.connect_pair(ctx)
        try:
            recv = bytearray(4096)
            r = helpers.tag_recv_buf(w2, recv, tag=1)
            s = helpers.tag_send_buf(ep12, bytes(4096), tag=1)
            r.wait([w1, w2], timeout=30.0)
            s.wait([w1, w2], timeout=30.0)
        finally:
            helpers.close_pair(w1, w2, ep12, ep21)
```

## Cross-NIC TCP with device pinning

```python
import ucx as u

with u.Config({"TLS": "tcp", "NET_DEVICES": "beth0"}) as cfg0:
    with u.Config({"TLS": "tcp", "NET_DEVICES": "beth1"}) as cfg1:
        with u.Context(int(u.Feature.TAG), config=cfg0) as ctx0:
            with u.Context(int(u.Feature.TAG), config=cfg1) as ctx1:
                w0, w1 = ctx0.create_worker(), ctx1.create_worker()
                ep = w0.connect(w1.address())
                # ... transfer, progressing both workers ...
                import ucx.helpers as helpers

                helpers.close_pair(w0, w1, ep)
```

## CUDA staging

```python
import ucx as u
import ucx.cuda as ucuda

addr, n = ucuda.device_addr_len(tensor)  # torch CUDA tensor, duck-typed
ucuda.synchronize(tensor)  # drain the producing stream first
m = ctx.mem_map(addr, n, int(u.MemoryType.CUDA), owner=tensor)
ep.tag_send_nbx(addr, n, tag=1, memory_type=int(u.MemoryType.CUDA))
```

Needs a UCX built with `--with-cuda` (`cuda_copy` transport); otherwise map
or send fails and callers should skip the GPU stage.
