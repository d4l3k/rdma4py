"""Transport selection, IPv6 utilities, and connection helpers.

These build on the raw UCP objects in :mod:`ucx._ucx`. The raw
``Config``/``Context``/``Worker``/``Endpoint`` API remains available for
callers that want full control over ``TLS`` and device selection.
"""

from __future__ import annotations

import os
import socket

from . import _ucx


def _tls_available(tls: str, features: int = 1) -> bool:
    """Return whether a ``TLS`` transport list can create a context/worker."""
    try:
        with _ucx.Config({"TLS": tls}) as cfg:
            with _ucx.Context(features, config=cfg) as ctx:
                with ctx.create_worker():
                    pass
    except Exception:
        return False
    return True


def select_tls(prefer: str | None = None) -> str:
    """Pick the best usable ``TLS`` setting, trying ``prefer`` first.

    Falls back through hardware transports to ``tcp`` and finally ``all``.
    Raises :class:`RuntimeError` when nothing usable is found.
    """
    candidates = []
    if prefer:
        candidates.append(prefer)
    for tls in (
        "rc_x,dc_x,tcp",
        "rc_x,tcp",
        "rc_v,tcp",
        "ud_x,tcp",
        "ud_v,tcp",
        "tcp",
        "all",
    ):
        if tls not in candidates:
            candidates.append(tls)
    for tls in candidates:
        if _tls_available(tls):
            return tls
    raise RuntimeError("no usable UCX TLS transport found")


def ipv6_loopback_available() -> bool:
    """Whether ``::1`` is reachable (gates the IPv6 benchmark path)."""
    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.settimeout(2.0)
        try:
            s.bind(("::1", 0))
        finally:
            s.close()
        return True
    except OSError:
        return False


def loopback_config(tls: str = "tcp") -> "_ucx.Config":
    """Return a :class:`Config` pinned to IPv6-capable loopback transports."""
    return _ucx.Config({"TLS": tls, "TCP_AF_PRIO": "inet6"})


def global_ipv6_addrs() -> list[str]:
    """Return non-link-local IPv6 addresses assigned to local interfaces."""
    addrs = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6):
            ip = info[4][0].split("%")[0]
            if ip == "::1" or ip.lower().startswith("fe80:"):
                continue
            if ip not in addrs:
                addrs.append(ip)
    except socket.gaierror:
        pass
    return addrs


def net_devices() -> list[str]:
    """Return RDMA device ports (e.g. ``mlx5_0:1``) for ``NET_DEVICES``.

    These names suit the ibverbs transports; TCP endpoints want interface
    names from :func:`net_interfaces` instead.
    """
    devs: list[str] = []
    base = "/sys/class/infiniband"
    if os.path.isdir(base):
        for dev in sorted(os.listdir(base)):
            ports = os.path.join(base, dev, "ports")
            if not os.path.isdir(ports):
                continue
            for port in sorted(os.listdir(ports)):
                state = os.path.join(ports, port, "state")
                try:
                    with open(state) as fh:
                        if "ACTIVE" not in fh.read():
                            continue
                except OSError:
                    continue
                devs.append(f"{dev}:{port}")
    return devs


def net_interfaces(up_only: bool = True) -> list[str]:
    """Return network interface names (e.g. ``beth0``) for TCP pinning."""
    ifaces: list[str] = []
    base = "/sys/class/net"
    if not os.path.isdir(base):
        return ifaces
    for iface in sorted(os.listdir(base)):
        if iface == "lo":
            continue
        if up_only:
            try:
                with open(os.path.join(base, iface, "operstate")) as fh:
                    if fh.read().strip() != "up":
                        continue
            except OSError:
                continue
        ifaces.append(iface)
    return ifaces


def buf_addr_len(obj, writable=False):
    """Return ``(addr, nbytes)`` for a buffer-like object.

    Supports ``bytes`` (read-only unless ``writable`` is false),
    ``bytearray``, C-contiguous ``memoryview``, numpy arrays
    (``ctypes.data`` + ``nbytes``), and torch-like tensors (``data_ptr()``
    + ``numel()`` × ``element_size()``). No import of either library is
    required — they are duck-typed, mirroring ``ibverbs.helpers``.
    """
    if isinstance(obj, bytes):
        if writable:
            raise ValueError("bytes is read-only; need a writable buffer")
        if len(obj) == 0:
            return (0, 0)
        return (_bytes_addr(obj), len(obj))
    if isinstance(obj, bytearray):
        import ctypes

        if len(obj) == 0:
            return (0, 0)
        return (ctypes.addressof(ctypes.c_char.from_buffer(obj)), len(obj))
    if isinstance(obj, memoryview):
        if obj.nbytes == 0:
            return (0, 0)
        if not obj.c_contiguous:
            raise ValueError("memoryview must be C-contiguous")
        if writable and obj.readonly:
            raise ValueError("memoryview is read-only; need writable")
        import ctypes

        return (ctypes.addressof(ctypes.c_char.from_buffer(obj)), obj.nbytes)
    if hasattr(obj, "data_ptr"):  # torch.Tensor-like
        is_cuda = getattr(obj, "is_cuda", None)
        if callable(is_cuda):
            try:
                is_cuda()
            except Exception:
                pass
        is_contiguous = getattr(obj, "is_contiguous", None)
        if callable(is_contiguous) and not is_contiguous():
            raise ValueError("tensor must be contiguous")
        addr = int(obj.data_ptr())
        n = int(obj.numel()) * int(obj.element_size())
        return (addr, n)
    if hasattr(obj, "ctypes") and hasattr(obj, "nbytes"):  # numpy.ndarray
        flags = getattr(obj, "flags", None)
        if flags is not None and not bool(getattr(flags, "c_contiguous", False)):
            raise ValueError("array must be C-contiguous")
        return (int(obj.ctypes.data), int(obj.nbytes))
    raise TypeError("unsupported buffer type: %r" % type(obj))


def _bytes_addr(data: bytes) -> int:
    """Payload address of a live ``bytes`` object.

    CPython-specific: reads ``ob_sval`` through the ``PyBytesObject``
    layout. The caller must retain ``data`` (passed as ``owner``) so the
    address stays valid; ``bytes`` is immutable so it never moves.
    """
    import ctypes

    class _PyBytes(ctypes.Structure):
        _fields_ = [
            ("ob_refcnt", ctypes.c_ssize_t),
            ("ob_type", ctypes.c_void_p),
            ("ob_size", ctypes.c_ssize_t),
            ("ob_shash", ctypes.c_ssize_t),
            ("ob_sval", ctypes.c_char),
        ]

    base = ctypes.addressof(_PyBytes.from_address(id(data)))
    return base + _PyBytes.ob_sval.offset


def tag_send_buf(ep, data, tag, **kwargs):
    """Send buffer-like ``data``; retains it until completion."""
    addr, n = buf_addr_len(data)
    return ep.tag_send_nbx(addr, n, tag, owner=data, **kwargs)


def tag_recv_buf(worker, buf, tag, **kwargs):
    """Post a receive into writable buffer-like ``buf``; retains it."""
    addr, n = buf_addr_len(buf, writable=True)
    return worker.tag_recv_nbx(addr, n, tag, owner=buf, **kwargs)


def close_pair(w1, w2, *eps, timeout=10.0):
    """Flush-close ``eps`` while progressing both workers, then close them.

    Flush-close is two-sided in UCX: teardown only completes while the peer
    worker is progressed. Idempotent for already-closed handles.
    """
    for ep in eps:
        try:
            ep.close(timeout=timeout, progress=[w1, w2])
        except _ucx.UcxError:
            pass  # dealloc force-closes the rest best-effort
    for w in (w1, w2):
        w.close()


def connect_pair(ctx):
    """Create two workers on ``ctx`` connected in both directions.

    Returns ``(w1, w2, ep12, ep21)``. Close endpoints before workers.
    """
    w1 = ctx.create_worker()
    try:
        w2 = ctx.create_worker()
    except Exception:
        w1.close()
        raise
    try:
        ep12 = w1.connect(w2.address())
    except Exception:
        w2.close()
        w1.close()
        raise
    try:
        ep21 = w2.connect(w1.address())
    except Exception:
        ep12.close()
        w2.close()
        w1.close()
        raise
    # Drive initial wire-up on both workers.
    for _ in range(100):
        w1.progress()
        w2.progress()
    return (w1, w2, ep12, ep21)
