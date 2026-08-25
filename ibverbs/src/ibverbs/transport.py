"""High-level connected RDMA transport built on the verbs transfer scheduler.

The factory owns local device resources and creates memory registrations.  A
transport owns a connected group of RC queue pairs and exposes opaque bind
information for an application-provided control plane. Applications remain
responsible for registration lifetime, bind exchange, and connection policy.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import IntFlag
from pathlib import Path
from typing import Any, Sequence

from ._ibverbs import get_device_list
from .enums import AccessFlags, PortState
from .helpers import QPInfo, register_tensor
from .transfer import (
    RdmaReadRequest,
    RdmaTransferBatch,
    RdmaTransferScheduler,
    RdmaWriteRequest,
)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _device_driver(device_name: str) -> str | None:
    path = Path(f"/sys/class/infiniband/{device_name}/device/driver")
    try:
        return path.resolve().name
    except OSError:
        return None


def _is_link_local(raw: bytes) -> bool:
    return len(raw) == 16 and raw[0] == 0xFE and (raw[1] & 0xC0) == 0x80


def _select_gid(context: Any, device_name: str, port: int, gid_index: int | None):
    if gid_index is not None:
        return int(gid_index), context.query_gid(port, int(gid_index))

    port_attr = context.query_port(port)
    best = None
    for index in range(port_attr.gid_tbl_len):
        gid = context.query_gid(port, index)
        raw = bytes(gid.raw)
        if raw == b"\x00" * 16:
            continue
        gid_type = _read_text(
            Path(
                f"/sys/class/infiniband/{device_name}/ports/{port}/"
                f"gid_attrs/types/{index}"
            )
        )
        score = 4 if gid_type is not None and "v2" in gid_type.lower() else 0
        if not _is_link_local(raw):
            score += 2
        if best is None or score > best[0]:
            best = (score, index, gid)
    if best is None:
        raise RuntimeError(
            f"No usable GID found for RDMA device {device_name} port {port}"
        )
    return best[1], best[2]


class RdmaAccess(IntFlag):
    """Remote operations that a peer may perform on local resources."""

    NONE = 0
    READ = 1
    WRITE = 2


def _verbs_remote_access(access: RdmaAccess | int) -> int:
    access = RdmaAccess(access)
    verbs_access = 0
    if access & RdmaAccess.READ:
        verbs_access |= AccessFlags.REMOTE_READ
    if access & RdmaAccess.WRITE:
        verbs_access |= AccessFlags.REMOTE_WRITE
    return verbs_access


@dataclass(frozen=True)
class RemoteMemory:
    """Serializable address and remote key for a registered memory range."""

    address: int
    rkey: int
    nbytes: int

    @classmethod
    def from_registration(cls, registration: Any, nbytes: int | None = None):
        if nbytes is None:
            nbytes = getattr(registration, "length", None)
        if nbytes is None:
            raise ValueError("nbytes is required when registration has no length")
        return cls(int(registration.addr), int(registration.rkey), int(nbytes))


class RdmaTransportFactory:
    """Own one selected RDMA device context and protection domain."""

    def __init__(
        self,
        context: Any,
        pd: Any,
        *,
        device_name: str,
        port: int,
        gid_index: int,
        gid: Any,
    ) -> None:
        self.context = context
        self.pd = pd
        self.device_name = device_name
        self.port = int(port)
        self.gid_index = int(gid_index)
        self.gid = gid
        self._transports: list[RdmaTransport] = []
        self._closed = False

    @classmethod
    def open(
        cls,
        *,
        device_name: str | None = None,
        port: int | None = None,
        gid_index: int | None = None,
        exclude_drivers: Sequence[str] = ("efa",),
    ) -> "RdmaTransportFactory":
        """Open the first active RC-capable device path matching the request."""
        devices = list(get_device_list())
        if device_name is not None:
            devices = [device for device in devices if device.name == device_name]
            if not devices:
                raise RuntimeError(f"RDMA device {device_name!r} was not found")

        excluded = set(exclude_drivers)
        last_error: Exception | None = None
        for device in devices:
            if device_name is None and _device_driver(device.name) in excluded:
                continue
            context = None
            try:
                context = device.open()
                device_attr = context.query_device()
                ports = (
                    [int(port)]
                    if port is not None
                    else range(1, device_attr.phys_port_cnt + 1)
                )
                for candidate_port in ports:
                    port_attr = context.query_port(candidate_port)
                    if (
                        port_attr.state != PortState.ACTIVE
                        or port_attr.gid_tbl_len <= 0
                    ):
                        continue
                    selected_index, gid = _select_gid(
                        context, device.name, candidate_port, gid_index
                    )
                    pd = context.alloc_pd()
                    return cls(
                        context,
                        pd,
                        device_name=device.name,
                        port=candidate_port,
                        gid_index=selected_index,
                        gid=gid,
                    )
            except Exception as error:
                last_error = error
            if context is not None:
                context.close()

        detail = f": {last_error}" if last_error is not None else ""
        raise RuntimeError(f"No active RC-capable RDMA device is available{detail}")

    @property
    def closed(self) -> bool:
        return self._closed

    def create_transport(
        self,
        *,
        qp_count: int = 1,
        queue_depth: int = 64,
        chunk_size: int = 1 << 20,
    ) -> "RdmaTransport":
        if self._closed:
            raise RuntimeError("RDMA transport factory is closed")
        scheduler = RdmaTransferScheduler.create(
            self.context,
            self.pd,
            qp_count=qp_count,
            queue_depth=queue_depth,
            chunk_size=chunk_size,
        )
        transport = RdmaTransport(self, scheduler)
        self._transports.append(transport)
        return transport

    def register_tensor(
        self,
        tensor: Any,
        remote_access: RdmaAccess | int = RdmaAccess.NONE,
    ):
        if self._closed:
            raise RuntimeError("RDMA transport factory is closed")
        access = AccessFlags.LOCAL_WRITE | _verbs_remote_access(remote_access)
        return register_tensor(self.pd, tensor, access)

    def close(self) -> None:
        if self._closed:
            return
        first_error = None
        for transport in list(self._transports):
            try:
                transport.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self._transports.clear()
        for resource_name in ("pd", "context"):
            resource = getattr(self, resource_name, None)
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
            setattr(self, resource_name, None)
        self._closed = True
        if first_error is not None:
            raise first_error

    def __enter__(self) -> "RdmaTransportFactory":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


class RdmaTransport:
    """Connected multi-QP transport created by :class:`RdmaTransportFactory`."""

    def __init__(
        self,
        factory: RdmaTransportFactory,
        scheduler: RdmaTransferScheduler,
    ) -> None:
        self.factory = factory
        self.scheduler = scheduler
        port_attr = factory.context.query_port(factory.port)
        self.bind_info = tuple(
            info.to_bytes()
            for info in scheduler.local_infos(
                port_attr,
                factory.gid,
                port=factory.port,
            )
        )
        self._lock = asyncio.Lock()

    @property
    def connection_info(self) -> bytes | tuple[bytes, ...]:
        if len(self.bind_info) == 1:
            return self.bind_info[0]
        return self.bind_info

    def bind(self) -> bytes | tuple[bytes, ...]:
        """Return opaque local connection information for the control plane."""
        return self.connection_info

    @property
    def usable(self) -> bool:
        return not self.scheduler.closed and not self.scheduler.poisoned

    def connect(
        self,
        remote_info: bytes | Sequence[bytes],
        *,
        incoming_access: RdmaAccess | int = RdmaAccess.NONE,
    ) -> None:
        if isinstance(remote_info, bytes):
            remote_info = (remote_info,)
        self.scheduler.connect(
            tuple(QPInfo.from_bytes(info) for info in remote_info),
            port=self.factory.port,
            sgid_index=self.factory.gid_index,
            access=_verbs_remote_access(incoming_access),
        )

    async def read_many_async(
        self,
        requests: Sequence[RdmaReadRequest],
        *,
        timeout: float | None = 30.0,
        on_complete: Any = None,
    ) -> RdmaTransferBatch:
        async with self._lock:
            return await self.scheduler.read_many_async(
                requests,
                timeout=timeout,
                on_complete=on_complete,
            )

    async def write_many_async(
        self,
        requests: Sequence[RdmaWriteRequest],
        *,
        timeout: float | None = 30.0,
        on_complete: Any = None,
    ) -> RdmaTransferBatch:
        async with self._lock:
            return await self.scheduler.write_many_async(
                requests,
                timeout=timeout,
                on_complete=on_complete,
            )

    def close(self) -> None:
        if not self.scheduler.closed:
            self.scheduler.close()
        if self in self.factory._transports:
            self.factory._transports.remove(self)

    shutdown = close

    def __enter__(self) -> "RdmaTransport":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


__all__ = ["RdmaAccess", "RdmaTransport", "RdmaTransportFactory", "RemoteMemory"]
