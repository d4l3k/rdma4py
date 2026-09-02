import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")

TAG = 0xA11CE


def _roundtrip(pair, msg: bytes, tag=TAG):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(len(msg))
    r = helpers.tag_recv_buf(w2, recv, tag)
    s = helpers.tag_send_buf(ep12, msg, tag)
    r.wait([w1, w2])
    s.wait([w1, w2])
    assert r.length == len(msg)
    assert bytes(recv) == msg
    return r


def test_nbx_roundtrip_small(pair):
    r = _roundtrip(pair, b"hello ucx")
    assert r.done
    assert r.sender_tag == TAG


def test_nbx_roundtrip_1mb(pair):
    _roundtrip(pair, bytes(((i * 7) & 0xFF for i in range(1 << 20))))


def test_blocking_roundtrip(pair):
    w1, w2, ep12, ep21 = pair
    msg = b"blocking" * 100
    recv = bytearray(len(msg))
    req = helpers.tag_recv_buf(w2, recv, TAG)
    saddr, n = helpers.buf_addr_len(msg)
    ep12.tag_send(saddr, n, TAG, timeout=10.0)
    req.wait([w1, w2])
    assert bytes(recv) == msg


def test_blocking_recv(pair):
    w1, w2, ep12, ep21 = pair
    msg = b"reverse" * 64
    recv = bytearray(len(msg))
    raddr, n = helpers.buf_addr_len(recv, writable=True)
    req = w2.tag_recv_nbx(raddr, n, TAG + 1, owner=recv)
    saddr, sn = helpers.buf_addr_len(msg)
    ep12.tag_send(saddr, sn, TAG + 1, timeout=10.0)
    req.wait([w1, w2])
    assert bytes(recv) == msg


def test_short_message_length(pair):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(4096)
    r = helpers.tag_recv_buf(w2, recv, TAG)
    s = helpers.tag_send_buf(ep12, b"short", TAG)
    r.wait([w1, w2])
    s.wait([w1, w2])
    assert r.length == 5
    assert bytes(recv[:5]) == b"short"


def test_tag_mask(pair):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(8)
    r = helpers.tag_recv_buf(w2, recv, TAG)
    s = helpers.tag_send_buf(ep12, b"masked!!", TAG)
    r.wait([w1, w2])
    s.wait([w1, w2])
    assert r.length == 8


def test_request_test_and_wait(pair):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(16)
    r = helpers.tag_recv_buf(w2, recv, TAG)
    assert not r.done or r.test()
    s = helpers.tag_send_buf(ep12, b"0123456789abcdef", TAG)
    r.wait([w1, w2], timeout=10.0)
    assert r.done
    assert s.wait([w1, w2]).done


def test_length_before_done_raises(pair):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(16)
    raddr, n = helpers.buf_addr_len(recv, writable=True)
    r = w2.tag_recv_nbx(raddr, n, TAG + 9, owner=recv)
    try:
        with pytest.raises(RuntimeError):
            r.length  # noqa: B018 - property access must raise
        with pytest.raises(RuntimeError):
            r.sender_tag  # noqa: B018
    finally:
        r.cancel(w2)


def test_recv_timeout_cancels(pair):
    w1, w2, ep12, ep21 = pair
    recv = bytearray(16)
    raddr, n = helpers.buf_addr_len(recv, writable=True)
    with pytest.raises(ucx.UcxError):
        w2.tag_recv(raddr, n, TAG + 10, timeout=0.2, extra_workers=[w1])


def test_recv_readonly_buffer_raises(pair):
    with pytest.raises(ValueError):
        helpers.buf_addr_len(bytes(16), writable=True)


def test_send_null_address_raises(pair):
    w1, w2, ep12, ep21 = pair
    with pytest.raises(ValueError):
        ep12.tag_send_nbx(0, 64, TAG)
    with pytest.raises(ValueError):
        w2.tag_recv_nbx(0, 64, TAG)


def test_addr_roundtrip_host(pair):
    import ctypes

    w1, w2, ep12, ep21 = pair
    n = 4096
    src = (ctypes.c_uint8 * n)(*[(i & 0xFF) for i in range(n)])
    dst = (ctypes.c_uint8 * n)()
    r = w2.tag_recv_nbx(ctypes.addressof(dst), n, TAG)
    s = ep12.tag_send_nbx(ctypes.addressof(src), n, TAG)
    r.wait([w1, w2], timeout=10.0)
    s.wait([w1, w2], timeout=10.0)
    assert r.length == n
    assert bytes(dst) == bytes(src)


def test_addr_blocking(pair):
    import ctypes

    w1, w2, ep12, ep21 = pair
    n = 256
    src = (ctypes.c_uint8 * n)(*([7] * n))
    dst = (ctypes.c_uint8 * n)()
    r = w2.tag_recv_nbx(ctypes.addressof(dst), n, TAG)
    ep12.tag_send(ctypes.addressof(src), n, TAG, timeout=10.0)
    r.wait([w1, w2], timeout=10.0)
    assert bytes(dst) == bytes(src)
    s = ep12.tag_send_nbx(ctypes.addressof(src), n, TAG + 1)
    got = w2.tag_recv(
        ctypes.addressof(dst), n, TAG + 1, timeout=10.0, extra_workers=[w1]
    )
    s.wait([w1, w2], timeout=10.0)
    assert got == n
