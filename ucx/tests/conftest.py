"""Shared fixtures for the ucx test suite.

Loopback tests run over TCP/shared-memory and need no special hardware.
Tests that need a feature the host lacks are skipped, never failed.
"""

from __future__ import annotations

import os

import pytest

ucx = pytest.importorskip("ucx", reason="ucx extension not importable")
helpers = pytest.importorskip("ucx.helpers", reason="ucx.helpers not importable")
SKIP_HW = os.environ.get("RDMA4PY_SKIP_HARDWARE_TESTS") == "1"


@pytest.fixture(scope="session")
def tls():
    """A usable TLS setting, preferring plain TCP for portability."""
    for candidate in ("tcp", "all"):
        try:
            with ucx.Config({"TLS": candidate}):
                pass
            # A config that parses is not proof the transport works;
            # creating a worker is.
            with ucx.Config({"TLS": candidate}) as cfg:
                with ucx.Context(int(ucx.Feature.TAG), config=cfg):
                    pass
            return candidate
        except ucx.UcxError:
            continue
    pytest.skip("no usable UCX TLS transport on this host")


@pytest.fixture()
def ctx(tls):
    """A TAG context pinned to the session TLS."""
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as context:
            yield context


@pytest.fixture()
def pair(ctx):
    """Two workers on ``ctx`` connected in both directions."""
    w1, w2, ep12, ep21 = ucx.connect_pair(ctx)
    try:
        yield (w1, w2, ep12, ep21)
    finally:
        helpers.close_pair(w1, w2, ep12, ep21)


@pytest.fixture(scope="session")
def two_net_devices():
    """Two distinct UP interfaces for TCP cross-NIC tests, or a skip."""
    if SKIP_HW:
        pytest.skip("RDMA4PY_SKIP_HARDWARE_TESTS=1")
    ifaces = helpers.net_interfaces()
    if len(ifaces) >= 2:
        return ifaces[:2]
    pytest.skip(f"need 2 UP interfaces for cross-NIC tests, have {ifaces}")


@pytest.fixture(scope="session")
def cuda_env():
    """Torch + CUDA device index 0, or a skip."""
    torch = pytest.importorskip("torch", reason="torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    return torch
