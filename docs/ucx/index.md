# ucx

`ucx` is a low-level wrapper for UCX (UCP). It exposes contexts, workers,
endpoints, memory mappings, and tag send/receive with direct control over
transport selection (`TLS`, `NET_DEVICES`): TCP, ibverbs (`rc_verbs`,
`rc_x`, `dc_x`), EFA/SRD, and CUDA (`cuda_copy`, `gdr_copy`).

Requires UCX 1.23+ at build time for the full transport set; the runtime
negotiates `min(requested, installed)` and records it in
`Context.api_version`. CUDA and EFA transports need a UCX built with
`--with-cuda` / `--with-efa`; their tests skip otherwise.

## Setup

```python
import ucx as u

cfg = u.Config({"TLS": "tcp", "TCP_AF_PRIO": "inet6"})
ctx = u.Context(u.Feature.TAG, config=cfg)
w1 = ctx.create_worker()
w2 = ctx.create_worker()
ep = w1.connect(w2.address())

buf = bytearray(64)
r = u.tag_recv_buf(w2, buf, tag=1)
u.tag_send_buf(ep, b"hello", tag=1).wait([w1, w2])
r.wait([w1, w2])
```

Use `ucx.helpers.select_tls` to resolve a transport list against what the
host UCX actually supports, and `ucx.helpers.connect_pair` /
`ucx.helpers.close_pair` to wire and tear down worker pairs.

## Teardown order

Close children before parents: endpoints, then workers, then contexts.
`Endpoint.close` accepts the peer workers (`progress=[w1, w2]`) because
flush-close is two-sided in UCX. Closing a parent with live children raises
`UcxError` instead of aborting inside UCX teardown.
