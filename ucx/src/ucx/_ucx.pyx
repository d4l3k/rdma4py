# cython: language_level=3, embedsignature=True, binding=True
"""Low-level Cython bindings for UCX (UCP).

Every UCP resource is a RAII ``cdef class`` that owns its C handle and frees
it in ``__dealloc__``. Children keep a Python reference to their parent so the
garbage collector cannot free a parent before its children. UCP calls release
the GIL; only the call itself runs under ``nogil``.
"""

import time

from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint32_t, uint64_t, uintptr_t
from libc.string cimport memset
from cpython.bytes cimport PyBytes_AsString

cimport ucx._libucp as c


# --------------------------------------------------------------------------- #
# Runtime binding to libucp/libucs (dlopen/dlsym)
# --------------------------------------------------------------------------- #
# The exported UCP entry points are resolved at import time from
# libucp.so.0 / libucs.so.0 via dlopen instead of being hard-linked. The
# extension has no external NEEDED dependency (trivially manylinux-compliant)
# and raises a clean ImportError when UCX is absent.

cdef extern from "dlfcn.h" nogil:
    void *dlopen(const char *filename, int flag)
    void *dlsym(void *handle, const char *symbol)
    char *dlerror()
    int RTLD_NOW
    int RTLD_GLOBAL
    int RTLD_LOCAL

ctypedef c.ucs_status_t (*fp_config_read)(const char *, const char *, c.ucp_config_t **) noexcept nogil
ctypedef void (*fp_config_release)(c.ucp_config_t *) noexcept nogil
ctypedef c.ucs_status_t (*fp_config_modify)(c.ucp_config_t *, const char *, const char *) noexcept nogil
ctypedef void (*fp_get_version)(unsigned *, unsigned *, unsigned *) noexcept nogil
ctypedef const char *(*fp_get_version_string)() noexcept nogil
ctypedef const char *(*fp_status_string)(c.ucs_status_t) noexcept nogil
ctypedef c.ucs_status_t (*fp_init_version)(unsigned, unsigned, const c.ucp_params_t *, const c.ucp_config_t *, c.ucp_context_h *) noexcept nogil
ctypedef void (*fp_cleanup)(c.ucp_context_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_context_query)(c.ucp_context_h, c.ucp_context_attr_t *) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_create)(c.ucp_context_h, const c.ucp_worker_params_t *, c.ucp_worker_h *) noexcept nogil
ctypedef void (*fp_worker_destroy)(c.ucp_worker_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_query)(c.ucp_worker_h, c.ucp_worker_attr_t *) noexcept nogil
ctypedef void (*fp_worker_release_address)(c.ucp_worker_h, c.ucp_address_t *) noexcept nogil
ctypedef unsigned (*fp_worker_progress)(c.ucp_worker_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_wait)(c.ucp_worker_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_arm)(c.ucp_worker_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_signal)(c.ucp_worker_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_worker_get_efd)(c.ucp_worker_h, int *) noexcept nogil
ctypedef c.ucs_status_t (*fp_ep_create)(c.ucp_worker_h, const c.ucp_ep_params_t *, c.ucp_ep_h *) noexcept nogil
ctypedef void *(*fp_ep_close_nbx)(c.ucp_ep_h, const c.ucp_request_param_t *) noexcept nogil
ctypedef c.ucs_status_t (*fp_mem_map)(c.ucp_context_h, const c.ucp_mem_map_params_t *, c.ucp_mem_h *) noexcept nogil
ctypedef c.ucs_status_t (*fp_mem_unmap)(c.ucp_context_h, c.ucp_mem_h) noexcept nogil
ctypedef c.ucs_status_t (*fp_mem_query)(const c.ucp_mem_h, c.ucp_mem_attr_t *) noexcept nogil
ctypedef void *(*fp_tag_send_nbx)(c.ucp_ep_h, const void *, size_t, uint64_t, const c.ucp_request_param_t *) noexcept nogil
ctypedef void *(*fp_tag_recv_nbx)(c.ucp_worker_h, void *, size_t, uint64_t, uint64_t, const c.ucp_request_param_t *) noexcept nogil
ctypedef c.ucs_status_t (*fp_request_check_status)(void *) noexcept nogil
ctypedef c.ucs_status_t (*fp_tag_recv_request_test)(void *, c.ucp_tag_recv_info_t *) noexcept nogil
ctypedef void (*fp_request_cancel)(c.ucp_worker_h, void *) noexcept nogil
ctypedef void (*fp_request_free)(void *) noexcept nogil

cdef void *_ucp_handle = NULL
cdef void *_ucs_handle = NULL
cdef fp_config_read _v_config_read = NULL
cdef fp_config_release _v_config_release = NULL
cdef fp_config_modify _v_config_modify = NULL
cdef fp_get_version _v_get_version = NULL
cdef fp_get_version_string _v_get_version_string = NULL
cdef fp_status_string _v_status_string = NULL
cdef fp_init_version _v_init_version = NULL
cdef fp_cleanup _v_cleanup = NULL
cdef fp_context_query _v_context_query = NULL
cdef fp_worker_create _v_worker_create = NULL
cdef fp_worker_destroy _v_worker_destroy = NULL
cdef fp_worker_query _v_worker_query = NULL
cdef fp_worker_release_address _v_worker_release_address = NULL
cdef fp_worker_progress _v_worker_progress = NULL
cdef fp_worker_wait _v_worker_wait = NULL
cdef fp_worker_arm _v_worker_arm = NULL
cdef fp_worker_signal _v_worker_signal = NULL
cdef fp_worker_get_efd _v_worker_get_efd = NULL
cdef fp_ep_create _v_ep_create = NULL
cdef fp_ep_close_nbx _v_ep_close_nbx = NULL
cdef fp_mem_map _v_mem_map = NULL
cdef fp_mem_unmap _v_mem_unmap = NULL
cdef fp_mem_query _v_mem_query = NULL
cdef fp_tag_send_nbx _v_tag_send_nbx = NULL
cdef fp_tag_recv_nbx _v_tag_recv_nbx = NULL
cdef fp_request_check_status _v_request_check_status = NULL
cdef fp_tag_recv_request_test _v_tag_recv_request_test = NULL
cdef fp_request_cancel _v_request_cancel = NULL
cdef fp_request_free _v_request_free = NULL


cdef void *_req_sym(void *handle, const char *name) except NULL:
    cdef void *sym = dlsym(handle, name)
    if sym is NULL:
        raise ImportError(
            "libucp.so.0/libucs.so.0 does not export %r" % name.decode()
        )
    return sym


def _load_libucx():
    """Resolve all UCP entry points; raise ImportError when UCX is absent."""
    global _ucp_handle, _ucs_handle
    global _v_config_read, _v_config_release, _v_config_modify
    global _v_get_version, _v_get_version_string, _v_status_string
    global _v_init_version, _v_cleanup, _v_context_query
    global _v_worker_create, _v_worker_destroy, _v_worker_query
    global _v_worker_release_address, _v_worker_progress, _v_worker_wait
    global _v_worker_arm, _v_worker_signal, _v_worker_get_efd
    global _v_ep_create, _v_ep_close_nbx
    global _v_mem_map, _v_mem_unmap, _v_mem_query
    global _v_tag_send_nbx, _v_tag_recv_nbx
    global _v_request_check_status, _v_tag_recv_request_test
    global _v_request_cancel, _v_request_free
    if _v_init_version is not NULL:
        return
    _ucp_handle = dlopen(b"libucp.so.0", RTLD_NOW | RTLD_GLOBAL)
    if _ucp_handle is NULL:
        raise ImportError(
            "libucp.so.0 not found; install UCX 1.23+ "
            "(https://openucx.org) to use ucx"
        )
    _ucs_handle = dlopen(b"libucs.so.0", RTLD_NOW | RTLD_GLOBAL)
    if _ucs_handle is NULL:
        raise ImportError("libucs.so.0 not found; install UCX 1.23+")
    _v_config_read = <fp_config_read>_req_sym(_ucp_handle, b"ucp_config_read")
    _v_config_release = <fp_config_release>_req_sym(_ucp_handle, b"ucp_config_release")
    _v_config_modify = <fp_config_modify>_req_sym(_ucp_handle, b"ucp_config_modify")
    _v_get_version = <fp_get_version>_req_sym(_ucp_handle, b"ucp_get_version")
    _v_get_version_string = <fp_get_version_string>_req_sym(_ucp_handle, b"ucp_get_version_string")
    _v_status_string = <fp_status_string>_req_sym(_ucs_handle, b"ucs_status_string")
    _v_init_version = <fp_init_version>_req_sym(_ucp_handle, b"ucp_init_version")
    _v_cleanup = <fp_cleanup>_req_sym(_ucp_handle, b"ucp_cleanup")
    _v_context_query = <fp_context_query>_req_sym(_ucp_handle, b"ucp_context_query")
    _v_worker_create = <fp_worker_create>_req_sym(_ucp_handle, b"ucp_worker_create")
    _v_worker_destroy = <fp_worker_destroy>_req_sym(_ucp_handle, b"ucp_worker_destroy")
    _v_worker_query = <fp_worker_query>_req_sym(_ucp_handle, b"ucp_worker_query")
    _v_worker_release_address = <fp_worker_release_address>_req_sym(_ucp_handle, b"ucp_worker_release_address")
    _v_worker_progress = <fp_worker_progress>_req_sym(_ucp_handle, b"ucp_worker_progress")
    _v_worker_wait = <fp_worker_wait>_req_sym(_ucp_handle, b"ucp_worker_wait")
    _v_worker_arm = <fp_worker_arm>_req_sym(_ucp_handle, b"ucp_worker_arm")
    _v_worker_signal = <fp_worker_signal>_req_sym(_ucp_handle, b"ucp_worker_signal")
    _v_worker_get_efd = <fp_worker_get_efd>_req_sym(_ucp_handle, b"ucp_worker_get_efd")
    _v_ep_create = <fp_ep_create>_req_sym(_ucp_handle, b"ucp_ep_create")
    _v_ep_close_nbx = <fp_ep_close_nbx>_req_sym(_ucp_handle, b"ucp_ep_close_nbx")
    _v_mem_map = <fp_mem_map>_req_sym(_ucp_handle, b"ucp_mem_map")
    _v_mem_unmap = <fp_mem_unmap>_req_sym(_ucp_handle, b"ucp_mem_unmap")
    _v_mem_query = <fp_mem_query>_req_sym(_ucp_handle, b"ucp_mem_query")
    _v_tag_send_nbx = <fp_tag_send_nbx>_req_sym(_ucp_handle, b"ucp_tag_send_nbx")
    _v_tag_recv_nbx = <fp_tag_recv_nbx>_req_sym(_ucp_handle, b"ucp_tag_recv_nbx")
    _v_request_check_status = <fp_request_check_status>_req_sym(_ucp_handle, b"ucp_request_check_status")
    _v_tag_recv_request_test = <fp_tag_recv_request_test>_req_sym(_ucp_handle, b"ucp_tag_recv_request_test")
    _v_request_cancel = <fp_request_cancel>_req_sym(_ucp_handle, b"ucp_request_cancel")
    _v_request_free = <fp_request_free>_req_sym(_ucp_handle, b"ucp_request_free")


_load_libucx()


# --------------------------------------------------------------------------- #
# Status-pointer handling and errors
# --------------------------------------------------------------------------- #
# Replicates the UCS_PTR_IS_ERR / UCS_PTR_IS_PTR / UCS_PTR_STATUS macros from
# <ucs/type/status.h>: a NULL return means immediate success, a small
# negative-valued pointer is an encoded error, anything else is a live request.

cdef int _UCS_OK = 0
cdef int _UCS_INPROGRESS = 1
cdef int64_t _UCS_ERR_LAST = -100

cdef inline bint _ptr_is_err(void *ptr) noexcept nogil:
    return <uintptr_t>ptr >= <uintptr_t>(<int64_t>_UCS_ERR_LAST)

cdef inline bint _ptr_is_request(void *ptr) noexcept nogil:
    return ((<uintptr_t>ptr - 1)
            < (<uintptr_t>(<int64_t>_UCS_ERR_LAST) - 1))

cdef inline c.ucs_status_t _ptr_status(void *ptr) noexcept nogil:
    if _ptr_is_request(ptr):
        return _UCS_INPROGRESS
    return <c.ucs_status_t>(<int64_t>ptr)


class UcxError(OSError):
    """A failed UCP operation, carrying the ``ucs_status_t`` code."""

    def __init__(self, status, message=None):
        self.status = int(status)
        super().__init__(
            self.status, message if message is not None else status_string(self.status)
        )


def status_string(status):
    """Return the ``ucs_status_string`` message for a status code."""
    cdef c.ucs_status_t st = <c.ucs_status_t>int(status)
    cdef const char *msg
    with nogil:
        msg = _v_status_string(st)
    if msg is NULL:
        return "unknown UCS status %d" % int(status)
    return msg.decode(errors="replace")


cdef void _check(c.ucs_status_t status) except *:
    if status != _UCS_OK:
        raise UcxError(int(status))


# Requested UCP API version (UCX 1.23).
REQUESTED_API_MAJOR = 1
REQUESTED_API_MINOR = 23


def get_version():
    """Return the runtime UCX ``(major, minor, release, string)`` version."""
    cdef unsigned major = 0
    cdef unsigned minor = 0
    cdef unsigned release = 0
    cdef const char *s
    with nogil:
        _v_get_version(&major, &minor, &release)
        s = _v_get_version_string()
    text = s.decode(errors="replace") if s is not NULL else ""
    return (int(major), int(minor), int(release), text)


def _runtime_version_tuple():
    v = get_version()
    return (v[0], v[1])


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

cdef class Config:
    """UCP configuration table (``ucp_config_t``).

    Reads ``UCX_*`` environment variables at creation; :meth:`modify` then
    overrides individual keys such as ``TLS`` or ``NET_DEVICES``.
    """

    cdef c.ucp_config_t *_cfg

    def __cinit__(self, dict options=None):
        cdef c.ucs_status_t status
        self._cfg = NULL
        with nogil:
            status = _v_config_read(NULL, NULL, &self._cfg)
        if status != _UCS_OK or self._cfg is NULL:
            self._cfg = NULL
            raise UcxError(int(status))
        if options:
            for key, value in options.items():
                self.modify(key, value)

    def __dealloc__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Release the config table; idempotent."""
        if self._cfg is not NULL:
            _v_config_release(self._cfg)
            self._cfg = NULL

    @property
    def closed(self):
        """Whether this config has been released."""
        return self._cfg is NULL

    def modify(self, name, value):
        """Set configuration key ``name`` to ``value`` (both str-like)."""
        if self._cfg is NULL:
            raise UcxError(-5, "config is closed")  # UCS_ERR_INVALID_PARAM
        cdef bytes n = bytes(str(name), "utf-8")
        cdef bytes v = bytes(str(value), "utf-8")
        cdef const char *cn = n
        cdef const char *cv = v
        cdef c.ucs_status_t status
        with nogil:
            status = _v_config_modify(self._cfg, cn, cv)
        _check(status)


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #

cdef class Context:
    """UCP application context (``ucp_context_h``).

    ``features`` is a bitmask of :class:`ucx.enums.Feature` values. Requests
    API version 1.23, or the runtime library version when older, recording
    the version actually negotiated in :attr:`api_version`.
    """

    cdef c.ucp_context_h _ctx
    cdef public tuple api_version
    cdef object _config  # optional Config kept alive for the context lifetime
    cdef object _workers  # live Workers; teardown order is enforced

    def __cinit__(self, uint64_t features, Config config=None, name=None,
                  size_t estimated_num_eps=0):
        cdef c.ucp_params_t params
        cdef c.ucp_config_t *cfg = NULL
        cdef c.ucp_context_h ctx = NULL
        cdef c.ucs_status_t status
        cdef bytes name_b = None
        cdef unsigned req_major = 0
        cdef unsigned req_minor = 0
        self._ctx = NULL
        self._workers = set()
        memset(&params, 0, sizeof(params))
        # UCP_PARAM_FIELD_FEATURES (bit 0).
        params.field_mask = <uint64_t>1
        params.features = features
        if name is not None:
            name_b = bytes(str(name), "utf-8")
            params.name = name_b
            # UCP_PARAM_FIELD_NAME (bit 8).
            params.field_mask |= (<uint64_t>1 << 8)
        if estimated_num_eps:
            params.estimated_num_eps = estimated_num_eps
            # UCP_PARAM_FIELD_ESTIMATED_NUM_EPS (bit 6).
            params.field_mask |= (<uint64_t>1 << 6)
        if config is not None:
            if config._cfg is NULL:
                raise UcxError(-5, "config is closed")
            cfg = config._cfg
            self._config = config
        runtime = _runtime_version_tuple()
        wanted = (REQUESTED_API_MAJOR, REQUESTED_API_MINOR)
        negotiated = runtime if runtime < wanted else wanted
        req_major = negotiated[0]
        req_minor = negotiated[1]
        with nogil:
            status = _v_init_version(req_major, req_minor,
                                     &params, cfg, &ctx)
        if status != _UCS_OK or ctx is NULL:
            self._ctx = NULL
            self.api_version = ()
            raise UcxError(int(status))
        self._ctx = ctx
        self.api_version = negotiated

    def __dealloc__(self):
        # Never raise: release children best-effort, then clean up.
        try:
            self._abandon()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Destroy the context; idempotent.

        Raises :class:`UcxError` when workers are still open: close
        children before parents (see :func:`ucx.helpers.close_pair`).
        """
        if self._workers:
            raise UcxError(-5, "close workers before their context")
        if self._ctx is not NULL:
            _v_cleanup(self._ctx)
            self._ctx = NULL

    def _abandon(self):
        """Force-release children and destroy; best effort, no flush."""
        for w in list(self._workers):
            try:
                w._abandon()
            except Exception:
                pass
        if self._ctx is not NULL:
            _v_cleanup(self._ctx)
            self._ctx = NULL

    @property
    def closed(self):
        """Whether this context has been destroyed."""
        return self._ctx is NULL

    def query_memory_types(self):
        """Return the bitmask of memory types supported by this context."""
        if self._ctx is NULL:
            raise UcxError(-5, "context is closed")
        cdef c.ucp_context_attr_t attr
        memset(&attr, 0, sizeof(attr))
        # UCP_CONTEXT_ATTR_FIELD_MEMORY_TYPES (bit 2).
        attr.field_mask = (<uint64_t>1 << 2)
        cdef c.ucs_status_t status
        with nogil:
            status = _v_context_query(self._ctx, &attr)
        _check(status)
        return int(attr.memory_types)

    def query_thread_mode(self):
        """Return the thread mode (``UCS_THREAD_MODE_*``) of this context."""
        if self._ctx is NULL:
            raise UcxError(-5, "context is closed")
        cdef c.ucp_context_attr_t attr
        memset(&attr, 0, sizeof(attr))
        # UCP_CONTEXT_ATTR_FIELD_THREAD_MODE (bit 1).
        attr.field_mask = (<uint64_t>1 << 1)
        cdef c.ucs_status_t status
        with nogil:
            status = _v_context_query(self._ctx, &attr)
        _check(status)
        return int(attr.thread_mode)

    def create_worker(self):
        """Create a :class:`Worker` on this context with default parameters."""
        if self._ctx is NULL:
            raise UcxError(-5, "context is closed")
        return Worker(self)

    def mem_map(self, uintptr_t address, size_t length, int memory_type=0,
                owner=None):
        """Register ``address``/``length`` and return a :class:`Memory`.

        ``owner`` (e.g. the buffer object) is retained for the mapping
        lifetime. ``memory_type`` is a ``UCS_MEMORY_TYPE_*`` value
        (0 = host; see :class:`ucx.enums.MemoryType` and
        :func:`ucx.helpers.buf_addr_len`).
        """
        if self._ctx is NULL:
            raise UcxError(-5, "context is closed")
        return Memory(self, address, length, memory_type, owner)


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #

cdef class Worker:
    """UCP progress engine (``ucp_worker_h``) bound to a :class:`Context`."""

    cdef c.ucp_worker_h _worker
    cdef object _parent  # Context kept alive while the worker is open
    cdef object _endpoints  # live Endpoints; teardown order is enforced

    def __cinit__(self, Context parent):
        cdef c.ucp_worker_h worker = NULL
        cdef c.ucp_worker_params_t params
        cdef c.ucs_status_t status
        self._worker = NULL
        self._endpoints = set()
        if parent._ctx is NULL:
            raise UcxError(-5, "context is closed")
        memset(&params, 0, sizeof(params))
        with nogil:
            status = _v_worker_create(parent._ctx, &params, &worker)
        if status != _UCS_OK or worker is NULL:
            raise UcxError(int(status))
        self._worker = worker
        self._parent = parent
        parent._workers.add(self)

    def __dealloc__(self):
        # Never raise: release endpoints best-effort, then destroy.
        try:
            self._abandon()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Destroy the worker; idempotent.

        Raises :class:`UcxError` when endpoints are still open: close
        children before parents (see :func:`ucx.helpers.close_pair`).
        """
        if self._endpoints:
            raise UcxError(-5, "close endpoints before their worker")
        self._destroy()

    def _destroy(self):
        if self._worker is not NULL:
            _v_worker_destroy(self._worker)
            self._worker = NULL
        cdef Context parent = <Context?>self._parent
        if parent is not None:
            parent._workers.discard(self)

    def _abandon(self):
        """Force-release endpoints and destroy; best effort, no flush."""
        if self._endpoints is not None:
            for ep in list(self._endpoints):
                try:
                    ep._abandon()
                except Exception:
                    pass
        try:
            self._destroy()
        except Exception:
            pass

    @property
    def closed(self):
        """Whether this worker has been destroyed."""
        return self._worker is NULL

    @property
    def context(self):
        """The parent :class:`Context`."""
        return self._parent

    def _require_open(self):
        if self._worker is NULL:
            raise UcxError(-5, "worker is closed")
        cdef Context ctx = <Context>self._parent
        if ctx._ctx is NULL:
            raise UcxError(-5, "worker context is closed")

    def progress(self):
        """Drive progress once; return the number of events progressed."""
        self._require_open()
        cdef unsigned n
        with nogil:
            n = _v_worker_progress(self._worker)
        return int(n)

    def wait(self):
        """Block until an event arrives (requires armed worker)."""
        self._require_open()
        cdef c.ucs_status_t status
        with nogil:
            status = _v_worker_wait(self._worker)
        _check(status)

    def arm(self):
        """Arm the worker for edge-triggered wakeup; ``True`` if armed."""
        self._require_open()
        cdef c.ucs_status_t status
        with nogil:
            status = _v_worker_arm(self._worker)
        if status == _UCS_OK:
            return True
        return False

    def signal(self):
        """Wake a worker blocked in :meth:`wait`."""
        self._require_open()
        cdef c.ucs_status_t status
        with nogil:
            status = _v_worker_signal(self._worker)
        _check(status)

    def event_fd(self):
        """Return the event file descriptor for external polling."""
        self._require_open()
        cdef int fd = -1
        cdef c.ucs_status_t status
        with nogil:
            status = _v_worker_get_efd(self._worker, &fd)
        _check(status)
        return int(fd)

    def address(self):
        """Return this worker's address as bytes for :meth:`connect`."""
        self._require_open()
        cdef c.ucp_worker_attr_t attr
        cdef c.ucs_status_t status
        memset(&attr, 0, sizeof(attr))
        # UCP_WORKER_ATTR_FIELD_ADDRESS (bit 1).
        attr.field_mask = (<uint64_t>1 << 1)
        with nogil:
            status = _v_worker_query(self._worker, &attr)
        _check(status)
        try:
            return bytes((<char *>attr.address)[:attr.address_length])
        finally:
            with nogil:
                _v_worker_release_address(self._worker, attr.address)

    def connect(self, address):
        """Create an :class:`Endpoint` to the worker at ``address`` (bytes)."""
        self._require_open()
        return Endpoint(self, bytes(address))

    cdef Request _tag_recv_ptr(self, void *ptr, size_t n, uint64_t tag,
                               uint64_t tag_mask, object owner):
        cdef c.ucp_request_param_t param
        cdef c.ucp_tag_recv_info_t info
        memset(&param, 0, sizeof(param))
        # UCP_OP_ATTR_FIELD_RECV_INFO (bit 7): report length on completion.
        param.op_attr_mask = (<uint32_t>1 << 7)
        param.recv_info.tag_info = &info
        cdef void *req_ptr
        with nogil:
            req_ptr = _v_tag_recv_nbx(self._worker, ptr, n,
                                      tag, tag_mask, &param)
        if req_ptr is NULL:
            # Immediate completion: length is in the recv info.
            return _completed_request(True, info.length, info.sender_tag,
                                      owner)
        if _ptr_is_err(req_ptr):
            raise UcxError(_ptr_status(req_ptr))
        return _live_request(req_ptr, True, owner)

    def tag_recv_nbx(self, uintptr_t addr, size_t length, uint64_t tag,
                     uint64_t tag_mask=0xFFFFFFFFFFFFFFFF, owner=None):
        """Post a tag receive into ``addr``/``length``; returns a Request.

        ``owner`` (e.g. the buffer object) is retained until completion;
        pass ``None`` only when the caller guarantees the memory outlives
        the request (see :func:`ucx.helpers.tag_recv_buf` for buffers).
        A receive that completes immediately yields an already-done request.
        """
        self._require_open()
        if addr == 0 and length != 0:
            raise ValueError("address must be non-null")
        return self._tag_recv_ptr(<void *>addr, length, tag, tag_mask, owner)

    def tag_recv(self, uintptr_t addr, size_t length, uint64_t tag,
                 uint64_t tag_mask=0xFFFFFFFFFFFFFFFF,
                 double timeout=10.0, extra_workers=None):
        """Receive one tag message into ``addr``/``length``; return its size."""
        self._require_open()
        req = self.tag_recv_nbx(addr, length, tag, tag_mask)
        try:
            req.wait([self] + list(extra_workers or []), timeout)
        except Exception:
            req.cancel(self)
            raise
        return req.length

    def tag_recv(self, buf, uint64_t tag, uint64_t tag_mask=0xFFFFFFFFFFFFFFFF,
                 double timeout=10.0, extra_workers=None):
        """Receive one tag message into writable ``buf``; return its length.

        Progresses this worker (plus ``extra_workers``) until the receive
        completes or ``timeout`` seconds elapse.
        """
        self._require_open()
        req = self.tag_recv_nbx(buf, tag, tag_mask)
        try:
            req.wait([self] + list(extra_workers or []), timeout)
        except Exception:
            req.cancel(self)
            raise
        return req.length


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #

cdef Request _completed_request(bint is_recv, size_t length,
                                uint64_t sender_tag, object buf):
    cdef Request req = Request.__new__(Request)
    req._req = NULL
    req._done = True
    req._freed = True
    req._cancelled = False
    req._is_recv = is_recv
    req._length = length
    req._sender_tag = sender_tag
    req._buf = buf
    return req

cdef Request _live_request(void *req_ptr, bint is_recv, object buf):
    cdef Request req = Request.__new__(Request)
    req._req = req_ptr
    req._done = False
    req._freed = False
    req._cancelled = False
    req._is_recv = is_recv
    req._length = 0
    req._sender_tag = 0
    req._buf = buf
    return req


cdef class Request:
    """An in-flight ``*_nbx`` operation.

    Holds the user buffer alive until completion. :meth:`test` polls once;
    :meth:`wait` drives workers' progress until done or the timeout expires.
    """

    cdef void *_req
    cdef bint _done
    cdef bint _freed
    cdef bint _cancelled
    cdef bint _is_recv
    cdef size_t _length
    cdef uint64_t _sender_tag
    cdef object _buf

    def __dealloc__(self):
        if not self._freed and self._req is not NULL:
            _v_request_free(self._req)
            self._req = NULL
            self._freed = True

    @property
    def done(self):
        """Whether the operation has completed (or been cancelled)."""
        return bool(self._done)

    @property
    def length(self):
        """Received length in bytes (tag receives, once done)."""
        if not self._done:
            raise RuntimeError("request is not complete")
        return int(self._length)

    @property
    def sender_tag(self):
        """Sender tag of a completed tag receive."""
        if not self._done:
            raise RuntimeError("request is not complete")
        return int(self._sender_tag)

    cdef void _finalize(self, c.ucs_status_t status) except *:
        if self._is_recv and status == _UCS_OK:
            info = self._query_info()
            self._length = info[1]
            self._sender_tag = info[0]
        with nogil:
            _v_request_free(self._req)
        self._req = NULL
        self._freed = True
        self._done = True
        self._buf = None
        if status != _UCS_OK and not self._cancelled:
            raise UcxError(int(status))

    cdef tuple _query_info(self):
        cdef c.ucp_tag_recv_info_t info
        cdef c.ucs_status_t status
        memset(&info, 0, sizeof(info))
        with nogil:
            status = _v_tag_recv_request_test(self._req, &info)
        if status != _UCS_OK:
            return (0, 0)
        return (int(info.sender_tag), int(info.length))

    def test(self):
        """Poll once; return ``True`` when done (raises on error finish)."""
        if self._done:
            return True
        if self._req is NULL:
            return True
        cdef c.ucs_status_t status
        with nogil:
            status = _v_request_check_status(self._req)
        if status == _UCS_INPROGRESS:
            return False
        self._finalize(status)
        return True

    def wait(self, workers, double timeout=10.0):
        """Drive ``workers``' progress until done; return ``self``."""
        cdef double deadline = time.monotonic() + timeout
        cdef Worker w
        while not self.test():
            for w in workers:
                w.progress()
            if self._done:
                break
            if time.monotonic() >= deadline:
                raise UcxError(-20, "operation timed out")  # TIMED_OUT
        return self

    def cancel(self, Worker worker=None):
        """Cancel the operation; suppresses the completion error."""
        if self._done or self._req is NULL:
            self._done = True
            return
        self._cancelled = True
        if worker is not None and worker._worker is not NULL:
            with nogil:
                _v_request_cancel(worker._worker, self._req)


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #

cdef class Endpoint:
    """A UCP connection to one remote worker (``ucp_ep_h``)."""

    cdef c.ucp_ep_h _ep
    cdef object _worker  # Worker kept alive while the endpoint is open

    def __cinit__(self, Worker worker, address):
        cdef c.ucp_ep_params_t params
        cdef c.ucp_ep_h ep = NULL
        cdef c.ucs_status_t status
        self._ep = NULL
        if worker._worker is NULL:
            raise UcxError(-5, "worker is closed")
        cdef bytes addr = bytes(address)
        memset(&params, 0, sizeof(params))
        # UCP_EP_PARAM_FIELD_REMOTE_ADDRESS (bit 0).
        params.field_mask = <uint64_t>1
        params.address = <c.ucp_address_t *>PyBytes_AsString(addr)
        with nogil:
            status = _v_ep_create(worker._worker, &params, &ep)
        if status != _UCS_OK or ep is NULL:
            raise UcxError(int(status))
        self._ep = ep
        self._worker = worker
        worker._endpoints.add(self)

    def __dealloc__(self):
        # Best effort: a live endpoint here means close() was skipped.
        try:
            self._abandon()
        except Exception:
            pass

    def _abandon(self):
        """Force-close without flush; best effort, discards registration."""
        if self._ep is not NULL:
            try:
                self._force_close()
            except Exception:
                pass
            self._ep = NULL
        cdef Worker worker = <Worker?>self._worker
        if worker is not None:
            worker._endpoints.discard(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _force_close(self):
        cdef c.ucp_request_param_t param
        memset(&param, 0, sizeof(param))
        # UCP_OP_ATTR_FIELD_FLAGS (bit 4) + UCP_EP_CLOSE_FLAG_FORCE (bit 0).
        param.op_attr_mask = (<uint32_t>1 << 4)
        param.flags = <uint32_t>1
        cdef void *req_ptr
        with nogil:
            req_ptr = _v_ep_close_nbx(self._ep, &param)
        self._drive_close(req_ptr, 60.0, (self._worker,))

    cdef void _drive_close(self, void *req_ptr, double timeout,
                           object workers) except *:
        if req_ptr is NULL:
            return
        if _ptr_is_err(req_ptr):
            raise UcxError(_ptr_status(req_ptr))
        cdef double deadline = time.monotonic() + timeout
        cdef c.ucs_status_t status
        while True:
            for w in workers:
                w.progress()
            with nogil:
                status = _v_request_check_status(req_ptr)
            if status != _UCS_INPROGRESS:
                break
            if time.monotonic() >= deadline:
                with nogil:
                    _v_request_free(req_ptr)
                raise UcxError(-20, "endpoint close timed out")
        with nogil:
            _v_request_free(req_ptr)
        if status != _UCS_OK:
            raise UcxError(int(status))

    def close(self, double timeout=10.0, progress=()):
        """Flush and close the endpoint; idempotent.

        Flush-close is a two-sided operation: pass the peer workers in
        ``progress`` (e.g. ``ep.close(progress=[w1, w2])``) so connection
        teardown completes. Without peer progress the close times out and
        the handle stays live for a retry.
        """
        if self._ep is NULL:
            return
        cdef c.ucp_request_param_t param
        memset(&param, 0, sizeof(param))
        cdef void *req_ptr
        with nogil:
            req_ptr = _v_ep_close_nbx(self._ep, &param)
        try:
            self._drive_close(req_ptr, timeout,
                              (self._worker,) + tuple(progress or ()))
        except UcxError:
            # Leave the handle live so close() can be retried.
            raise
        self._ep = NULL
        (<Worker>self._worker)._endpoints.discard(self)

    @property
    def closed(self):
        """Whether this endpoint has been closed."""
        return self._ep is NULL

    @property
    def worker(self):
        """The parent :class:`Worker`."""
        return self._worker

    def _require_open(self):
        if self._ep is NULL:
            raise UcxError(-5, "endpoint is closed")
        cdef Worker w = <Worker>self._worker
        if w._worker is NULL:
            raise UcxError(-5, "endpoint worker is closed")
        if (<Context>w._parent)._ctx is NULL:
            raise UcxError(-5, "endpoint context is closed")

    cdef Request _tag_send_ptr(self, const void *ptr, size_t n,
                               uint64_t tag, object owner, memory_type):
        cdef c.ucp_request_param_t param
        memset(&param, 0, sizeof(param))
        if memory_type is not None:
            # UCP_OP_ATTR_FIELD_MEMORY_TYPE (bit 6).
            param.op_attr_mask = (<uint32_t>1 << 6)
            param.memory_type = int(memory_type)
        cdef void *req_ptr
        with nogil:
            req_ptr = _v_tag_send_nbx(self._ep, ptr, n, tag, &param)
        if req_ptr is NULL:
            return _completed_request(False, n, 0, owner)
        if _ptr_is_err(req_ptr):
            raise UcxError(_ptr_status(req_ptr))
        return _live_request(req_ptr, False, owner)

    def tag_send_nbx(self, uintptr_t addr, size_t length, uint64_t tag,
                     memory_type=None, owner=None):
        """Post a tag send from ``addr``/``length``; returns a Request.

        ``owner`` (e.g. the buffer object) is retained until completion;
        pass ``None`` only when the caller guarantees the memory outlives
        the request (see :func:`ucx.helpers.tag_send_buf` for buffers).
        ``memory_type`` optionally pins the ``UCS_MEMORY_TYPE_*`` hint
        (needed for device pointers; see :mod:`ucx.cuda`).
        """
        self._require_open()
        if addr == 0 and length != 0:
            raise ValueError("address must be non-null")
        return self._tag_send_ptr(<const void *>addr, length, tag, owner,
                                  memory_type)

    def tag_send(self, uintptr_t addr, size_t length, uint64_t tag,
                 double timeout=10.0, memory_type=None):
        """Send one tag message, driving progress to completion."""
        self._require_open()
        req = self.tag_send_nbx(addr, length, tag, memory_type)
        try:
            req.wait([self._worker], timeout)
        except Exception:
            req.cancel(self._worker)
            raise


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #

cdef class Memory:
    """A UCP memory mapping (``ucp_mem_h``) over a host or device range."""

    cdef c.ucp_mem_h _mem
    cdef object _parent  # Context kept alive while mapped
    cdef object _obj  # buffer owner retained for the mapping lifetime

    def __cinit__(self, Context parent, uintptr_t address, size_t length,
                  int memory_type=0, owner=None):
        cdef c.ucp_mem_map_params_t params
        cdef c.ucp_mem_h memh = NULL
        cdef c.ucs_status_t status
        if parent._ctx is NULL:
            raise UcxError(-5, "context is closed")
        memset(&params, 0, sizeof(params))
        # ADDRESS (bit 0) | LENGTH (bit 1) | MEMORY_TYPE (bit 4).
        params.field_mask = (<uint64_t>1 | (<uint64_t>1 << 1)
                             | (<uint64_t>1 << 4))
        params.address = <void *>address
        params.length = length
        params.memory_type = memory_type
        with nogil:
            status = _v_mem_map(parent._ctx, &params, &memh)
        if status != _UCS_OK or memh is NULL:
            raise UcxError(int(status))
        self._mem = memh
        self._parent = parent
        self._obj = owner

    def __dealloc__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Unmap the memory; idempotent (close children before parents)."""
        if self._mem is not NULL:
            if (<Context>self._parent)._ctx is not NULL:
                _v_mem_unmap((<Context>self._parent)._ctx, self._mem)
            self._mem = NULL
            self._obj = None

    @property
    def closed(self):
        """Whether this mapping has been released."""
        return self._mem is NULL

    def query(self):
        """Return ``(address, length, memory_type)`` for this mapping."""
        if self._mem is NULL:
            raise UcxError(-5, "memory is closed")
        if (<Context>self._parent)._ctx is NULL:
            raise UcxError(-5, "memory context is closed")
        cdef c.ucp_mem_attr_t attr
        memset(&attr, 0, sizeof(attr))
        # ADDRESS (bit 0) | LENGTH (bit 1) | MEM_TYPE (bit 2).
        attr.field_mask = (<uint64_t>1 | (<uint64_t>1 << 1)
                           | (<uint64_t>1 << 2))
        cdef c.ucs_status_t status
        with nogil:
            status = _v_mem_query(self._mem, &attr)
        _check(status)
        return (int(<uintptr_t>attr.address), int(attr.length),
                int(attr.mem_type))
