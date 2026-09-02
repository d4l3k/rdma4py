import pytest

ucx = pytest.importorskip("ucx")


def test_get_version_shape():
    major, minor, release, text = ucx.get_version()
    assert (major, minor) >= (1, 19)
    assert release >= 0
    assert isinstance(text, str) and text


def test_status_string_ok():
    assert "success" in ucx.status_string(0).lower()


def test_status_string_error():
    assert ucx.status_string(-20)  # TIMED_OUT has a message


def test_error_carries_status():
    err = ucx.UcxError(-5)
    assert err.status == -5
    assert isinstance(err, OSError)
