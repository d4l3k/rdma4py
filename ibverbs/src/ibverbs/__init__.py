"""ibverbs: low-level Pythonic bindings for libibverbs (RDMA).

Quickstart::

    import ibverbs as ib

    dev = ib.get_device_list()[0]
    ctx = dev.open()
    pd = ctx.alloc_pd()
    cq = ctx.create_cq(16)
    mr = pd.reg_mr(buf_addr, nbytes,
                   ib.AccessFlags.LOCAL_WRITE | ib.AccessFlags.REMOTE_WRITE)
    qp = pd.create_qp(ib.QPInitAttr(send_cq=cq, recv_cq=cq))

The compiled fast paths live in :mod:`ibverbs._ibverbs`; enums in
:mod:`ibverbs.enums`; thin RC helpers in :mod:`ibverbs.helpers`.
"""

from __future__ import annotations

from ._ibverbs import (  # pyre-ignore[21]: Implemented by the Cython extension.
    AH,
    AHAttr,
    AsyncEvent,
    CMID,
    CompChannel,
    CompletionError,
    Context,
    CQ,
    Device,
    DeviceAttr,
    get_device_list,
    Gid,
    MR,
    PD,
    PortAttr,
    QP,
    QPCap,
    QPInitAttr,
    RecvWR,
    SendWR,
    SGE,
    SRQ,
    VerbsError,
    WC,
)
from ._version import __version__
from .enums import (
    AccessFlags,
    MTU,
    NodeType,
    PortState,
    QPAttrMask,
    QPState,
    QPType,
    SendFlags,
    WCFlags,
    WCOpcode,
    WCStatus,
    WROpcode,
)
from .helpers import (
    connect_rc,
    local_qp_info,
    QPInfo,
    register_tensor,
    reg_tensor,
    release_tensor_owner,
    tensor_addr_len,
)
from .transfer import (
    RdmaReadRequest,
    RdmaTransferBatch,
    RdmaTransferError,
    RdmaTransferRequest,
    RdmaTransferScheduler,
    RdmaTransferTimeout,
    RdmaWriteRequest,
)
from .transport import (
    RdmaAccess,
    RdmaTransport,
    RdmaTransportFactory,
    RemoteMemory,
)

__all__ = [
    "__version__",
    # handles / core
    "AH",
    "CQ",
    "MR",
    "PD",
    "QP",
    "SRQ",
    "AHAttr",
    "AsyncEvent",
    "CompChannel",
    "Context",
    "Device",
    "DeviceAttr",
    "Gid",
    "PortAttr",
    "QPCap",
    "QPInitAttr",
    "RecvWR",
    "SendWR",
    "SGE",
    "VerbsError",
    "CompletionError",
    "CMID",
    "WC",
    "get_device_list",
    # enums
    "AccessFlags",
    "MTU",
    "NodeType",
    "PortState",
    "QPAttrMask",
    "QPState",
    "QPType",
    "SendFlags",
    "WCFlags",
    "WCOpcode",
    "WCStatus",
    "WROpcode",
    # helpers
    "QPInfo",
    "connect_rc",
    "local_qp_info",
    "register_tensor",
    "reg_tensor",
    "release_tensor_owner",
    "tensor_addr_len",
    # high-level connected transport
    "RdmaAccess",
    "RdmaTransport",
    "RdmaTransportFactory",
    "RemoteMemory",
    # transfer scheduler
    "RdmaTransferBatch",
    "RdmaTransferError",
    "RdmaTransferRequest",
    "RdmaTransferScheduler",
    "RdmaTransferTimeout",
    "RdmaReadRequest",
    "RdmaWriteRequest",
]

# `ibverbs.cuda` (optional GPUDirect helpers) is intentionally NOT imported
# here so that plain `import ibverbs` never dlopens libcuda; import it
# explicitly with `import ibverbs.cuda` when you need it.
