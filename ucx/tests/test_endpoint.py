import gc

import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")


def test_close_idempotent(pair):
    w1, w2, ep12, ep21 = pair
    ep12.close()
    assert ep12.closed
    ep12.close()


def test_send_on_closed_raises(pair):
    w1, w2, ep12, ep21 = pair
    ep12.close()
    addr, n = helpers.buf_addr_len(b"x")
    with pytest.raises(ucx.UcxError):
        ep12.tag_send(addr, n, 1, timeout=1.0)


def test_dealloc_without_close(pair):
    w1, w2, ep12, ep21 = pair
    del ep12
    gc.collect()  # best-effort force-close must not crash
    assert not ep21.closed


def test_worker_close_with_live_endpoint_raises(pair):
    w1, w2, ep12, ep21 = pair
    with pytest.raises(ucx.UcxError):
        w1.close()
    assert not w1.closed
