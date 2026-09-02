"""Loopback over IPv6 (``::1``) TCP: the portable end-to-end signal."""

import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")

pytestmark = pytest.mark.skipif(
    not helpers.ipv6_loopback_available(),
    reason="no IPv6 loopback (::1) on this host",
)


def _ipv6_ctx():
    cfg = helpers.loopback_config()
    return cfg, ucx.Context(int(ucx.Feature.TAG), config=cfg)


@pytest.mark.parametrize("size", [8, 64, 4096, 65536, 1 << 20])
def test_ipv6_loopback_sizes(size):
    cfg, ctx = _ipv6_ctx()
    with cfg, ctx:
        w1, w2, ep12, ep21 = helpers.connect_pair(ctx)
        try:
            msg = bytes((i & 0xFF for i in range(size)))
            recv = bytearray(size)
            r = helpers.tag_recv_buf(w2, recv, size + 1)
            s = helpers.tag_send_buf(ep12, msg, size + 1)
            r.wait([w1, w2], timeout=30.0)
            s.wait([w1, w2], timeout=30.0)
            assert r.length == size
            assert bytes(recv[:size]) == msg
        finally:
            helpers.close_pair(w1, w2, ep12, ep21)


def test_ipv6_bidirectional():
    cfg, ctx = _ipv6_ctx()
    with cfg, ctx:
        w1, w2, ep12, ep21 = helpers.connect_pair(ctx)
        try:
            a, b = bytearray(1024), bytearray(1024)
            r1 = helpers.tag_recv_buf(w2, a, 101)
            r2 = helpers.tag_recv_buf(w1, b, 102)
            s1 = helpers.tag_send_buf(ep12, b"A" * 1024, 101)
            s2 = helpers.tag_send_buf(ep21, b"B" * 1024, 102)
            for r in (r1, r2, s1, s2):
                r.wait([w1, w2], timeout=30.0)
            assert bytes(a) == b"A" * 1024
            assert bytes(b) == b"B" * 1024
        finally:
            helpers.close_pair(w1, w2, ep12, ep21)
