"""Pythonic enums mirroring the UCX UCP/UCS ABI constants.

``UCS_BIT(n)`` values from ``<ucs/sys/compiler_def.h>`` are written as
``1 << n`` so this module needs no compiled component. Values follow UCX 1.23.
"""

from __future__ import annotations

from enum import IntEnum, IntFlag


class Feature(IntFlag):
    """UCP features requested at context creation (``UCP_FEATURE_*``)."""

    #: Tag-matching send/receive semantics.
    TAG = 1 << 0
    #: Remote memory access (put/get).
    RMA = 1 << 1
    #: 32-bit atomic operations.
    AMO32 = 1 << 2
    #: 64-bit atomic operations.
    AMO64 = 1 << 3
    #: Wakeup/event notification support.
    WAKEUP = 1 << 4
    #: Stream send/receive semantics.
    STREAM = 1 << 5
    #: Active-message semantics.
    AM = 1 << 6
    #: Exported memory-handle support.
    EXPORTED_MEMH = 1 << 7


class ThreadMode(IntEnum):
    """Thread-safety level (``UCS_THREAD_MODE_*``)."""

    SINGLE = 0
    SERIALIZED = 1
    MULTI = 2


class MemoryType(IntEnum):
    """Memory types understood by ``ucp_mem_map`` (``UCS_MEMORY_TYPE_*``)."""

    HOST = 0
    CUDA = 1
    CUDA_MANAGED = 2
    ROCM = 3
    ROCM_MANAGED = 4
    RDMA = 5
    ZE_HOST = 6
    ZE_DEVICE = 7
    ZE_MANAGED = 8
    LAST = 9
    UNKNOWN = 9


class Status(IntEnum):
    """Common ``ucs_status_t`` codes (negative values are errors)."""

    OK = 0
    INPROGRESS = 1
    ERR_NO_MESSAGE = -1
    ERR_NO_RESOURCE = -2
    ERR_IO_ERROR = -3
    ERR_NO_MEMORY = -4
    ERR_INVALID_PARAM = -5
    ERR_UNREACHABLE = -6
    ERR_INVALID_ADDR = -7
    ERR_NOT_IMPLEMENTED = -8
    ERR_MESSAGE_TRUNCATED = -9
    ERR_NO_PROGRESS = -10
    ERR_BUFFER_TOO_SMALL = -11
    ERR_NO_ELEM = -12
    ERR_SOME_CONNECTS_FAILED = -13
    ERR_NO_DEVICE = -14
    ERR_BUSY = -15
    ERR_CANCELED = -16
    ERR_SHMEM_SEGMENT = -17
    ERR_ALREADY_EXISTS = -18
    ERR_OUT_OF_RANGE = -19
    ERR_TIMED_OUT = -20
    ERR_EXCEEDS_LIMIT = -21
    ERR_UNSUPPORTED = -22
    ERR_REJECTED = -23
    ERR_NOT_CONNECTED = -24
    ERR_CONNECTION_RESET = -25


class EpCloseFlags(IntFlag):
    """Flags for ``ucp_ep_close_nbx`` (``UCP_EP_CLOSE_FLAG_*``)."""

    #: Release resources immediately, skipping a graceful flush.
    FORCE = 1 << 0


class MemMapFlags(IntFlag):
    """Flags for ``ucp_mem_map`` (``UCP_MEM_MAP_*``)."""

    NONBLOCK = 1 << 0
    ALLOCATE = 1 << 1
    FIXED = 1 << 2
