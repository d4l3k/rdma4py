"""Cross-NIC test: workers pinned to two different NICs (integration)."""

import pytest

ucx = pytest.importorskip("ucx")
helpers = pytest.importorskip("ucx.helpers")

pytestmark = pytest.mark.integration


def test_cross_nic_roundtrip(two_net_devices):
    dev0, dev1 = two_net_devices
    size = 65536
    with ucx.Config({"TLS": "tcp", "NET_DEVICES": dev0}) as cfg0:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg0) as ctx0:
            with ucx.Config({"TLS": "tcp", "NET_DEVICES": dev1}) as cfg1:
                with ucx.Context(int(ucx.Feature.TAG), config=cfg1) as ctx1:
                    w0 = ctx0.create_worker()
                    w1 = ctx1.create_worker()
                    try:
                        ep01 = w0.connect(w1.address())
                        ep10 = w1.connect(w0.address())
                        try:
                            msg = bytes((i & 0xFF for i in range(size)))
                            recv = bytearray(size)
                            r = helpers.tag_recv_buf(w1, recv, 1)
                            s = helpers.tag_send_buf(ep01, msg, 1)
                            r.wait([w0, w1], timeout=30.0)
                            s.wait([w0, w1], timeout=30.0)
                            assert bytes(recv) == msg
                        finally:
                            helpers.close_pair(w0, w1, ep01, ep10)
                    finally:
                        w0.close()
                        w1.close()
