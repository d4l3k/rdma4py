import pytest

ucx = pytest.importorskip("ucx")


def test_create_tag_context(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            assert not ctx.closed
            major, minor = ucx.get_version()[:2]
            assert ctx.api_version == (major, minor) or ctx.api_version == (1, 23)
        assert ctx.closed


def test_close_idempotent(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        ctx = ucx.Context(int(ucx.Feature.TAG), config=cfg)
        ctx.close()
        ctx.close()
        assert ctx.closed


def test_named_context(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg, name="ucx-test") as ctx:
            assert not ctx.closed


def test_memory_types_include_host(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            assert ctx.query_memory_types() & (1 << int(ucx.MemoryType.HOST))


def test_thread_mode_valid(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            assert ctx.query_thread_mode() in (0, 1, 2)


def test_worker_after_close_raises(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        ctx = ucx.Context(int(ucx.Feature.TAG), config=cfg)
        ctx.close()
        with pytest.raises(ucx.UcxError):
            ctx.create_worker()
        with pytest.raises(ucx.UcxError):
            ctx.query_memory_types()


def test_close_with_live_workers_raises(tls):
    # Closing a context with live workers must raise instead of aborting
    # inside UCX teardown.
    with ucx.Config({"TLS": tls}) as cfg:
        ctx = ucx.Context(int(ucx.Feature.TAG), config=cfg)
        w = ctx.create_worker()
        try:
            with pytest.raises(ucx.UcxError):
                ctx.close()
            assert not ctx.closed
        finally:
            w.close()
            ctx.close()
        assert ctx.closed


def test_ops_after_parent_close_raise(tls):
    with ucx.Config({"TLS": tls}) as cfg:
        ctx = ucx.Context(int(ucx.Feature.TAG), config=cfg)
        w = ctx.create_worker()
        w.close()
        ctx.close()
        with pytest.raises(ucx.UcxError):
            w.progress()
