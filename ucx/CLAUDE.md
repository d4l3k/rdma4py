# CLAUDE.md — ucx

Guidance for working on the `ucx` package (low-level UCX/UCP bindings).

## What this is

A Cython wrapper over UCX's `libucp`/`libucs`. The goal is a **faithful,
low-level** UCP API in Python that higher-level transports can be built on —
not a transport itself. Keep it thin: one Python object per UCP object
(`Context`, `Worker`, `Endpoint`, `Memory`), minimal policy, no hidden
threads, no runtime dependencies, and **no torch/CUDA linkage** (CUDA memory
works via raw addresses and `ucs_memory_type_t`).

Transports (TCP, ibverbs `rc_verbs`/`ud_verbs`/`rc_x`/`dc_x`, EFA/SRD,
`cuda_copy`/`gdr_copy`) are selected through UCP configuration (`TLS`,
`NET_DEVICES`) — see `helpers.select_tls()` — not through separate classes.

## Layout

```
ucx/
  pyproject.toml          # build (setuptools+Cython), metadata, pytest markers
  setup.py                # Extension; include path via pkg-config/UCX_INCLUDEDIR
  src/ucx/
    __init__.py           # public re-exports + __version__
    _libucp.pxd           # `cdef extern` declarations of <ucp/api/ucp.h>
    _ucx.pyx              # all cdef classes + tag send/recv logic (the binding)
    enums.py              # IntEnum/IntFlag mirrors of the UCP/UCS ABI
    helpers.py            # TLS selection, IPv6 helpers, worker-pair fixtures
    cuda.py               # optional CUDA memtype helpers (lazy libcuda)
  tests/
    conftest.py           # UCX version/transport fixtures, markers
    _pair.py              # connected Worker+Endpoint pair helpers
    test_*.py             # unit + integration (see README feature table)
  benchmarks/
    tag_lat.py            # tag latency over IPv6 loopback
    tag_bw.py             # tag bandwidth over IPv6 loopback
    cross_nic_gpu.py      # cross-NIC / cross-GPU matrix
```

## Build & test

```bash
# Dev venv lives at repo-root .venv (Python 3.9).
uv pip install --python ../.venv/bin/python -e . --no-build-isolation  # rebuild after .pyx/.pxd edits
../.venv/bin/python -m pytest -rs -q                          # run the suite
```

- Editing `.py` (enums/helpers/tests): no rebuild needed.
- Editing `.pyx` / `.pxd`: **must rebuild** (`uv pip install -e . --no-build-isolation`).
- The Cython-generated `_ucx.c` and the `.so` are git-ignored.
- Requires UCX **1.23+** headers at build time and `libucp.so.0`/`libucs.so.0`
  at runtime. Build UCX 1.23 from source with the transports needed:

```bash
./configure --prefix=/usr --with-verbs --with-cuda=/usr/local/cuda \
    --with-efa --with-gdrcopy --enable-mt
make -j"$(nproc)" && make install
```

## Linkage model: dlopen, not direct link (portability)

The extension is compiled against the UCX headers but is **not** linked
against `libucp`/`libucs`. `setup.py` uses `pkg-config` (packages
`ucx-ucp`/`ucx-ucs`/`ucx-uct`, falling back to `/usr/include`) for the header
path and links only `libdl`. At import, `_load_libucx()` in `_ucx.pyx`
`dlopen`s `libucp.so.0` then `libucs.so.0` (RTLD_NOW|RTLD_GLOBAL) and `dlsym`s
each UCP entry point into a typed function pointer (`_v_*`). Consequences:

- The `.so`'s only `NEEDED` is `libc` — no external dep for `auditwheel`, so a
  clean manylinux wheel; missing UCX → clean `ImportError`.
- Requests API version 1.23 via `ucp_init_version`; a runtime older than 1.23
  raises a clear error at `Context` creation (pure version/config queries still
  work so tests can report the skew instead of failing to import).
- Built as **abi3** (Limited API, floor 3.9) → one wheel for CPython 3.9+.

When adding a UCP call: declare its function-pointer type (`fp_*`), a `_v_*`
global, and a `_req_sym`/`dlsym` line in `_load_libucx`, then call `_v_*`.

## How the C API is declared (`_libucp.pxd`)

- Handles (`ucp_context_h`, `ucp_worker_h`, `ucp_ep_h`, `ucp_mem_h`) are
  opaque `void *` typedefs; param structs are declared **partially** — only
  the fields we touch. Cython trusts the real header for layout.
- `UCS_BIT(n)` constants are written out as Python-side `1 << n` in
  `enums.py`; the `.pxd` only declares structs, handles, and callback types.
- `ucs_status_ptr_t` (request-or-error) is `void *`; the `UCS_PTR_IS_ERR` /
  `UCS_PTR_IS_PTR` / `UCS_PTR_STATUS` macros are replicated in `_ucx.pyx`
  (`_ptr_is_err`, `_ptr_is_request`, `_ptr_status`) against `UCS_ERR_LAST`.
- `ucp_init` is a header `static inline` over `ucp_init_version`, so the
  binding `dlsym`s `ucp_init_version` directly (never references `ucp_init`
  by name).

## Conventions in `_ucx.pyx`

- **RAII:** each `cdef class` releases its handle in `__dealloc__` and in an
  idempotent `close()`; all are context managers.
- **Lifetime:** children hold a Python reference to their parent
  (`Worker`→`Context`, `Endpoint`→`Worker`) so the GC can't free a parent
  first, *and* parents track live children: `Context.close()` /
  `Worker.close()` raise `UcxError` when children are still open, because
  tearing down a parent with live children aborts inside UCX. Always close
  endpoints, then workers, then contexts (`helpers.close_pair` does this).
  `__dealloc__` force-releases children best-effort instead of raising.
- **Addresses:** the C layer takes integer `(addr, length)` pairs (never the
  buffer protocol, which the `cp39` limited API does not expose) plus an
  `owner` object retained to completion; `helpers.buf_addr_len` /
  `tag_send_buf` / `tag_recv_buf` adapt `bytes`/`bytearray`/`memoryview` /
  numpy / torch.
- **Endpoint close is two-sided:** `Endpoint.close()` drives `ucp_ep_close_nbx`
  (`FLUSH`) to completion and takes the peer workers (`progress=[w1, w2]`),
  because teardown only completes while the peer is progressed; without peer
  progress it times out and the handle stays live for a retry. `__dealloc__`
  uses `FORCE` best-effort.
- **GIL:** build C structs while holding the GIL, then wrap only the actual
  UCP call in `with nogil:`. Coercing a Python object inside `nogil` is a
  compile error — convert to a C local first.
- **Requests:** `tag_send_nbx`/`tag_recv_nbx` return `None` on immediate
  completion, otherwise a `Request` owning the `void *`. `Request.test()`
  maps to `ucp_request_check_status` (`True` when done); completion owns
  `ucp_request_free`. Blocking `tag_send`/`tag_recv` drive both workers'
  `ucp_worker_progress` until done or the timeout expires.
- **Errors:** UCP failures raise `UcxError(OSError)` carrying the `ucs_status_t`;
  `UcxError.status` and `status_string()` expose the code and message.
- **Byte order / tags:** tags are opaque 64-bit match bits; no byte swapping.

## Adding a wrapped call

1. Declare the C signature/struct fields in `_libucp.pxd` (partial is fine).
2. Add the `fp_*` typedef, `_v_*` global, and `_req_sym` line in `_ucx.pyx`;
   follow the RAII + GIL + error rules above; add new constants to `enums.py`.
3. Re-export new public names in `__init__.py` (and its `__all__`).
4. Write a test in `tests/` — a unit test if it needs no wire, otherwise add
   to the loopback/integration set. Rebuild, then `pytest`.

## UCX gotchas learned here (don't regress these)

- **Request pointers are not errors.** A non-NULL, non-error return from
  `*_nbx` is a live request: poll `ucp_request_check_status`, don't raise.
- **Progress both ends.** A tag send completes only while *both* workers are
  progressed; loopback tests must drive the same worker for send and recv.
- **TLS names differ by build.** `rc_x`/`dc_x`/`cuda_copy`/`gdr_copy`/EFA
  transports exist only in a UCX built with those options; always resolve the
  request through `helpers.select_tls()` and skip (never fail) when absent.
- **IPv6 loopback needs `TLS=tcp` reachability over `::1`.**
  `helpers.ipv6_loopback_available()` gates the benchmark path; link-local
  (`fe80::`) addresses do **not** loop back — use `::1` or a global address.
- **CUDA memory needs a memtype tag.** Host buffers map as
  `UCS_MEMORY_TYPE_HOST`; device pointers must map as
  `UCS_MEMORY_TYPE_CUDA` (`ucx.cuda.device_addr_len` wraps the duck-typed
  lookup) or the transfer silently falls back to staging.

## Hardware this was validated on

12× Mellanox mlx5 NICs (RoCEv2, Ethernet link layer), 8× NVIDIA H100, CUDA
driver 580.x, UCX 1.23, kernel 6.16.
