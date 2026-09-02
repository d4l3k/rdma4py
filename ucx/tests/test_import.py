import pytest

ucx = pytest.importorskip("ucx")


def test_version_attr():
    assert isinstance(ucx.__version__, str) and ucx.__version__


def test_all_exports_resolve():
    for name in ucx.__all__:
        assert getattr(ucx, name) is not None, name


def test_requested_api_is_1_23():
    assert (ucx.REQUESTED_API_MAJOR, ucx.REQUESTED_API_MINOR) == (1, 23)


def test_cuda_module_is_optional():
    import ucx.cuda as cuda

    assert callable(cuda.device_addr_len)
