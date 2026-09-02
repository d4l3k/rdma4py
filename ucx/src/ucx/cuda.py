"""Optional CUDA helpers for UCX memory mappings.

This module lazily ``dlopen``s ``libcuda`` and imports **no** torch and links
**no** CUDA at build time, so it adds no required dependency. It is duck-typed:
anything exposing ``data_ptr()`` (e.g. a torch CUDA tensor) works.

For torch, allocate with the VMM allocator so the memory is well-behaved for
peer access::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

Typical use::

    import ucx, ucx.cuda, torch
    t = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
    addr, n = ucx.cuda.device_addr_len(t)
    m = ctx.mem_map(addr, n, ucx.MemoryType.CUDA)
    ep.tag_send(t, tag=1, memory_type=ucx.MemoryType.CUDA)

Synchronize the CUDA stream that produced a tensor before the NIC reads it.
"""

from __future__ import annotations

import ctypes

_lib = None


def _cuda():
    global _lib
    if _lib is None:
        try:
            _lib = ctypes.CDLL("libcuda.so.1")
        except OSError as exc:
            raise RuntimeError(
                "libcuda.so.1 not found; CUDA helpers unavailable"
            ) from exc
    return _lib


def is_cuda_tensor(tensor) -> bool:
    """Whether ``tensor`` looks like a CUDA tensor (has ``data_ptr``)."""
    if not hasattr(tensor, "data_ptr"):
        return False
    is_cuda = getattr(tensor, "is_cuda", None)
    if callable(is_cuda):
        try:
            return bool(is_cuda())
        except Exception:
            return False
    # Duck-typed non-torch object with data_ptr(): assume device memory.
    return True


def device_addr_len(tensor):
    """Return ``(addr, nbytes)`` for a CUDA tensor-like object.

    Works with a torch CUDA tensor (``data_ptr()`` + ``numel()`` ×
    ``element_size()``). No import of torch is required.
    """
    if not is_cuda_tensor(tensor):
        raise TypeError("not a CUDA tensor-like object: %r" % type(tensor))
    is_contiguous = getattr(tensor, "is_contiguous", None)
    if callable(is_contiguous) and not is_contiguous():
        raise ValueError("tensor must be contiguous")
    addr = int(tensor.data_ptr())
    n = int(tensor.numel()) * int(tensor.element_size())
    if addr == 0 or n == 0:
        raise ValueError("tensor has null address or zero size")
    return addr, n


def synchronize(tensor) -> None:
    """Best-effort device synchronize covering ``tensor``'s device."""
    _cuda()  # ensure libcuda is present; raises a clear error otherwise
    try:
        import torch

        dev = tensor.device if hasattr(tensor, "device") else None
        if dev is not None:
            torch.cuda.synchronize(dev)
        else:
            torch.cuda.synchronize()
    except ImportError:
        pass
