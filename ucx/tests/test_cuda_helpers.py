import pytest

cuda = pytest.importorskip("ucx.cuda")


class _StubCudaTensor:
    def __init__(self, addr, n, contiguous=True, is_cuda=True):
        self._addr = addr
        self._n = n
        self._contiguous = contiguous
        self._is_cuda = is_cuda

    def data_ptr(self):
        return self._addr

    def numel(self):
        return self._n

    def element_size(self):
        return 1

    def is_contiguous(self):
        return self._contiguous

    def is_cuda(self):
        return self._is_cuda


def test_is_cuda_tensor():
    assert cuda.is_cuda_tensor(_StubCudaTensor(0x1000, 64))
    assert not cuda.is_cuda_tensor(_StubCudaTensor(0x1000, 64, is_cuda=False))
    assert not cuda.is_cuda_tensor(bytearray(8))
    assert not cuda.is_cuda_tensor(object())


def test_device_addr_len():
    addr, n = cuda.device_addr_len(_StubCudaTensor(0x1000, 64))
    assert (addr, n) == (0x1000, 64)


def test_device_addr_len_numpy_rejected():
    import numpy as np

    with pytest.raises(TypeError):
        cuda.device_addr_len(np.zeros(8, dtype="uint8"))


def test_noncontiguous_rejected():
    with pytest.raises(ValueError):
        cuda.device_addr_len(_StubCudaTensor(0x1000, 64, contiguous=False))


def test_null_addr_rejected():
    with pytest.raises(ValueError):
        cuda.device_addr_len(_StubCudaTensor(0, 64))
    with pytest.raises(ValueError):
        cuda.device_addr_len(_StubCudaTensor(0x1000, 0))
