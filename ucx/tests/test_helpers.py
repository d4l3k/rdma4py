import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")


def test_select_tls_returns_string():
    assert isinstance(helpers.select_tls("tcp"), str)


def test_select_tls_fallback():
    assert helpers.select_tls("no_such_transport_xyz")


def test_loopback_config():
    with helpers.loopback_config() as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg):
            pass


def test_ipv6_loopback_bool():
    assert isinstance(helpers.ipv6_loopback_available(), bool)


def test_global_ipv6_addrs_list():
    assert isinstance(helpers.global_ipv6_addrs(), list)


def test_net_devices_list():
    assert isinstance(helpers.net_devices(), list)
    assert isinstance(helpers.net_interfaces(), list)


def test_buf_addr_len_bytes():
    import ctypes

    addr, n = helpers.buf_addr_len(b"hello")
    assert n == 5 and addr != 0
    assert ctypes.string_at(addr, n) == b"hello"
    assert helpers.buf_addr_len(b"") == (0, 0)
    with pytest.raises(ValueError):
        helpers.buf_addr_len(b"hello", writable=True)


def test_buf_addr_len_bytearray():
    buf = bytearray(b"hello")
    addr, n = helpers.buf_addr_len(buf, writable=True)
    assert (addr, n) != (0, 0)
    import ctypes

    assert ctypes.string_at(addr, n) == b"hello"


def test_buf_addr_len_memoryview():
    buf = bytearray(b"hello")
    addr, n = helpers.buf_addr_len(memoryview(buf), writable=True)
    assert n == 5 and addr != 0
    with pytest.raises(ValueError):
        helpers.buf_addr_len(memoryview(b"hello"), writable=True)


def test_buf_addr_len_numpy():
    np = pytest.importorskip("numpy")
    a = np.arange(16, dtype="uint8")
    addr, n = helpers.buf_addr_len(a)
    assert (addr, n) == (int(a.ctypes.data), int(a.nbytes))


def test_buf_addr_len_rejects():
    with pytest.raises(TypeError):
        helpers.buf_addr_len(object())
    with pytest.raises(TypeError):
        helpers.buf_addr_len(12345)


def test_send_recv_buf_helpers(ctx):
    w1, w2, ep12, ep21 = helpers.connect_pair(ctx)
    try:
        recv = bytearray(5)
        r = helpers.tag_recv_buf(w2, recv, 9)
        s = helpers.tag_send_buf(ep12, b"hello", 9)
        r.wait([w1, w2])
        s.wait([w1, w2])
        assert bytes(recv) == b"hello"
    finally:
        helpers.close_pair(w1, w2, ep12, ep21)


def test_connect_pair(ctx):
    w1, w2, ep12, ep21 = helpers.connect_pair(ctx)
    try:
        msg = b"pair"
        recv = bytearray(len(msg))
        r = helpers.tag_recv_buf(w2, recv, 7)
        s = helpers.tag_send_buf(ep12, msg, 7)
        r.wait([w1, w2])
        s.wait([w1, w2])
        assert bytes(recv) == msg
    finally:
        helpers.close_pair(w1, w2, ep12, ep21)
