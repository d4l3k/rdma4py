from __future__ import annotations

from types import SimpleNamespace

import ibverbs as ib
import ibverbs.transport as transport_module
import pytest


class FakeResource:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakePD(FakeResource):
    def __init__(self, context):
        super().__init__()
        self.context = context


class FakeContext(FakeResource):
    def __init__(self):
        super().__init__()
        self.pd = FakePD(self)

    def query_device(self):
        return SimpleNamespace(phys_port_cnt=1)

    def query_port(self, port):
        assert port == 1
        return SimpleNamespace(
            state=ib.PortState.ACTIVE,
            gid_tbl_len=1,
            active_mtu=4,
            lid=1,
        )

    def query_gid(self, port, index):
        assert port == 1
        assert index == 0
        return SimpleNamespace(raw=b"\x01" * 16)

    def alloc_pd(self):
        return self.pd


class FakeDevice:
    name = "rdma0"

    def __init__(self, context):
        self.context = context

    def open(self):
        return self.context


class FakeScheduler:
    def __init__(self):
        self.closed = False
        self.poisoned = False
        self.connect_calls = []
        self.read_calls = []
        self.write_calls = []

    def local_infos(self, port_attr, gid, *, port):
        return (
            ib.QPInfo(1, 0, port_attr.lid, gid.raw, port, port_attr.active_mtu),
            ib.QPInfo(2, 0, port_attr.lid, gid.raw, port, port_attr.active_mtu),
        )

    def connect(self, remote_infos, **kwargs):
        self.connect_calls.append((tuple(remote_infos), kwargs))

    async def read_many_async(self, requests, **kwargs):
        self.read_calls.append((tuple(requests), kwargs))
        return "read-batch"

    async def write_many_async(self, requests, **kwargs):
        self.write_calls.append((tuple(requests), kwargs))
        return "write-batch"

    def close(self):
        self.closed = True


def test_factory_open_selects_active_path_and_owns_resources(monkeypatch):
    context = FakeContext()
    monkeypatch.setattr(
        transport_module,
        "get_device_list",
        lambda: [FakeDevice(context)],
    )
    monkeypatch.setattr(transport_module, "_device_driver", lambda _name: "mlx5")

    factory = ib.RdmaTransportFactory.open()

    assert factory.context is context
    assert factory.pd is context.pd
    assert factory.device_name == "rdma0"
    assert factory.port == 1
    assert factory.gid_index == 0

    factory.close()
    assert context.pd.closed
    assert context.closed


@pytest.mark.asyncio
async def test_transport_exposes_opaque_bind_connect_and_transfer_api(monkeypatch):
    context = FakeContext()
    factory = ib.RdmaTransportFactory(
        context,
        context.pd,
        device_name="rdma0",
        port=1,
        gid_index=0,
        gid=context.query_gid(1, 0),
    )
    scheduler = FakeScheduler()
    monkeypatch.setattr(
        transport_module.RdmaTransferScheduler,
        "create",
        lambda *_args, **_kwargs: scheduler,
    )

    transport = factory.create_transport(qp_count=2, queue_depth=8)

    assert isinstance(transport.connection_info, tuple)
    assert len(transport.connection_info) == 2
    assert transport.bind() == transport.connection_info
    transport.connect(
        transport.connection_info,
        incoming_access=ib.RdmaAccess.READ | ib.RdmaAccess.WRITE,
    )
    assert len(scheduler.connect_calls) == 1
    assert scheduler.connect_calls[0][1]["access"] == (
        ib.AccessFlags.REMOTE_READ | ib.AccessFlags.REMOTE_WRITE
    )

    assert await transport.read_many_async([], timeout=1) == "read-batch"
    assert await transport.write_many_async([], timeout=1) == "write-batch"

    transport.close()
    assert scheduler.closed
    factory.close()


def test_remote_memory_and_registration_are_factory_level(monkeypatch):
    context = FakeContext()
    factory = ib.RdmaTransportFactory(
        context,
        context.pd,
        device_name="rdma0",
        port=1,
        gid_index=0,
        gid=context.query_gid(1, 0),
    )
    registration = SimpleNamespace(addr=123, rkey=456, length=789)
    monkeypatch.setattr(
        transport_module,
        "register_tensor",
        lambda pd, tensor, access: (pd, tensor, access),
    )

    assert factory.register_tensor("tensor") == (
        context.pd,
        "tensor",
        ib.AccessFlags.LOCAL_WRITE,
    )
    assert ib.RemoteMemory.from_registration(registration) == ib.RemoteMemory(
        123, 456, 789
    )
    factory.close()
