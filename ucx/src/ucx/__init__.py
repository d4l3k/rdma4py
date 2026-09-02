"""ucx: low-level Pythonic bindings for UCX (UCP).

Quickstart::

    import ucx as u

    cfg = u.Config({"TLS": "tcp"})
    ctx = u.Context(u.Feature.TAG, config=cfg)
    w1 = ctx.create_worker()
    w2 = ctx.create_worker()
    ep = w1.connect(w2.address())
    ep.tag_send(b"hello", tag=1)
    buf = bytearray(64)
    n = w2.tag_recv(buf, tag=1, extra_workers=[w1])

The compiled paths live in :mod:`ucx._ucx`; enums in :mod:`ucx.enums`;
transport selection and connection helpers in :mod:`ucx.helpers`.
"""

from __future__ import annotations

from ._ucx import (  # pyre-ignore[21]: Implemented by the Cython extension.
    REQUESTED_API_MAJOR,
    REQUESTED_API_MINOR,
    Config,
    Context,
    Endpoint,
    Memory,
    Request,
    UcxError,
    get_version,
    status_string,
)
from ._version import __version__
from .enums import (
    EpCloseFlags,
    Feature,
    MemMapFlags,
    MemoryType,
    Status,
    ThreadMode,
)
from .helpers import (
    buf_addr_len,
    close_pair,
    connect_pair,
    ipv6_loopback_available,
    loopback_config,
    net_devices,
    net_interfaces,
    select_tls,
    tag_recv_buf,
    tag_send_buf,
)

__all__ = [
    "__version__",
    "REQUESTED_API_MAJOR",
    "REQUESTED_API_MINOR",
    # handles / core
    "Config",
    "Context",
    "Endpoint",
    "Memory",
    "Request",
    "UcxError",
    "get_version",
    "status_string",
    # enums
    "EpCloseFlags",
    "Feature",
    "MemMapFlags",
    "MemoryType",
    "Status",
    "ThreadMode",
    # helpers
    "buf_addr_len",
    "close_pair",
    "connect_pair",
    "ipv6_loopback_available",
    "loopback_config",
    "net_devices",
    "net_interfaces",
    "select_tls",
    "tag_recv_buf",
    "tag_send_buf",
]

# `ucx.cuda` (optional CUDA memtype helpers) is intentionally NOT imported
# here so that plain `import ucx` never dlopens libcuda; import it
# explicitly with `import ucx.cuda` when you need it.
