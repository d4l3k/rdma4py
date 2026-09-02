import pytest

ucx = pytest.importorskip("ucx")


def test_create_and_close():
    cfg = ucx.Config()
    assert not cfg.closed
    cfg.close()
    assert cfg.closed
    cfg.close()  # idempotent


def test_context_manager():
    with ucx.Config() as cfg:
        assert not cfg.closed
    assert cfg.closed


def test_modify_tls():
    with ucx.Config({"TLS": "tcp"}) as cfg:
        cfg.modify("TCP_AF_PRIO", "inet6")


def test_ctor_options():
    # Unknown keys are tolerated by ucp_config_modify (warned on use), but
    # valid keys apply: a bad TLS name fails at context creation.
    with ucx.Config({"TLS": "tcp", "TCP_AF_PRIO": "inet6"}) as cfg:
        assert not cfg.closed


def test_modify_after_close_raises():
    cfg = ucx.Config()
    cfg.close()
    with pytest.raises(ucx.UcxError):
        cfg.modify("TLS", "tcp")
