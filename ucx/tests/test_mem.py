import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")


def test_map_buffer(ctx):
    buf = bytearray(4096)
    addr, n = helpers.buf_addr_len(buf)
    with ctx.mem_map(addr, n, owner=buf) as m:
        assert not m.closed
        qaddr, length, mem_type = m.query()
        assert length == len(buf)
        assert mem_type == int(ucx.MemoryType.HOST)
        assert qaddr != 0
    assert m.closed


def test_map_int_address(ctx):
    import ctypes

    buf = bytearray(4096)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    with ctx.mem_map(addr, len(buf)) as m:
        _, length, _ = m.query()
        assert length == len(buf)


def test_close_idempotent(ctx):
    buf = bytearray(64)
    addr, n = helpers.buf_addr_len(buf)
    m = ctx.mem_map(addr, n, owner=buf)
    m.close()
    m.close()
    assert m.closed


def test_query_after_close_raises(ctx):
    buf = bytearray(64)
    addr, n = helpers.buf_addr_len(buf)
    m = ctx.mem_map(addr, n, owner=buf)
    m.close()
    with pytest.raises(ucx.UcxError):
        m.query()


def test_mem_map_cuda_memtype_host_ok(ctx):
    buf = bytearray(64)
    addr, n = helpers.buf_addr_len(buf)
    with ctx.mem_map(addr, n, int(ucx.MemoryType.HOST), owner=buf) as m:
        _, _, mem_type = m.query()
        assert mem_type == int(ucx.MemoryType.HOST)
