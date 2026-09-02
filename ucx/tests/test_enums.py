import pytest

ucx = pytest.importorskip("ucx")


def test_feature_bits():
    assert int(ucx.Feature.TAG) == 1 << 0
    assert int(ucx.Feature.RMA) == 1 << 1
    assert int(ucx.Feature.AMO32) == 1 << 2
    assert int(ucx.Feature.AMO64) == 1 << 3
    assert int(ucx.Feature.WAKEUP) == 1 << 4
    assert int(ucx.Feature.STREAM) == 1 << 5
    assert int(ucx.Feature.AM) == 1 << 6
    assert int(ucx.Feature.EXPORTED_MEMH) == 1 << 7
    combined = ucx.Feature.TAG | ucx.Feature.RMA
    assert int(combined) == 0b11


def test_status_codes():
    assert int(ucx.Status.OK) == 0
    assert int(ucx.Status.INPROGRESS) == 1
    assert int(ucx.Status.ERR_TIMED_OUT) == -20
    assert int(ucx.Status.ERR_CANCELED) == -16


def test_memory_types():
    assert int(ucx.MemoryType.HOST) == 0
    assert int(ucx.MemoryType.CUDA) == 1
    assert int(ucx.MemoryType.UNKNOWN) == int(ucx.MemoryType.LAST)


def test_thread_modes():
    assert int(ucx.ThreadMode.SINGLE) == 0
    assert int(ucx.ThreadMode.MULTI) == 2


def test_close_and_map_flags():
    assert int(ucx.EpCloseFlags.FORCE) == 1
    assert int(ucx.MemMapFlags.ALLOCATE) == 1 << 1
