import pytest

ucx = pytest.importorskip("ucx")


def test_address_roundtrip(ctx):
    with ctx.create_worker() as w:
        addr = w.address()
        assert isinstance(addr, bytes) and len(addr) > 0
        with w.connect(addr):
            pass


def test_close_idempotent(ctx):
    w = ctx.create_worker()
    w.close()
    assert w.closed
    w.close()


def test_context_manager(ctx):
    with ctx.create_worker() as w:
        assert not w.closed
    assert w.closed


def test_progress_returns_int(ctx):
    with ctx.create_worker() as w:
        assert isinstance(w.progress(), int)


def test_event_fd(ctx):
    with ctx.create_worker() as w:
        # -1 means the transport has no event fd; otherwise a valid fd.
        assert isinstance(w.event_fd(), int)
        assert isinstance(w.arm(), bool)


def test_ops_after_close_raise(ctx):
    w = ctx.create_worker()
    w.close()
    with pytest.raises(ucx.UcxError):
        w.progress()
    with pytest.raises(ucx.UcxError):
        w.address()
    with pytest.raises(ucx.UcxError):
        w.connect(b"\x00")


def test_worker_holds_context(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        ctx = ucx.Context(int(ucx.Feature.TAG), config=cfg)
        w = ctx.create_worker()
        parent = w.context
        assert parent is ctx
        del ctx
        # Still usable: the worker retains its parent context.
        assert w.address()
        w.close()
