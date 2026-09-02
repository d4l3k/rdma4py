"""GPU-direct test: CUDA tensor roundtrip (gpu mark; skips without support)."""

import pytest

ucx = pytest.importorskip("ucx")

pytestmark = pytest.mark.gpu


def _cuda_tls_usable():
    try:
        with ucx.Config({"TLS": "cuda_copy,tcp,self"}) as cfg:
            with ucx.Context(int(ucx.Feature.TAG), config=cfg):
                pass
        return True
    except ucx.UcxError:
        return False


def test_gpu_to_gpu_tag(cuda_env):
    torch = cuda_env
    import ucx.cuda as cudamod

    if not _cuda_tls_usable():
        pytest.skip("UCX without cuda_copy transport")
    dev = torch.device("cuda:0")
    src = torch.arange(4096, dtype=torch.uint8, device=dev)
    torch.cuda.synchronize(dev)
    addr, n = cudamod.device_addr_len(src)
    with ucx.Config({"TLS": "cuda_copy,tcp,self"}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            try:
                with ctx.mem_map(addr, n, int(ucx.MemoryType.CUDA)):
                    pass
            except ucx.UcxError:
                pytest.skip("UCX cannot map CUDA memory on this host")
            w1, w2, ep12, ep21 = ucx.connect_pair(ctx)
            try:
                dst = torch.zeros(4096, dtype=torch.uint8, device=dev)
                daddr, dn = cudamod.device_addr_len(dst)
                r = w2.tag_recv_nbx(daddr, dn, 1)
                s = ep12.tag_send_nbx(addr, n, 1, memory_type=int(ucx.MemoryType.CUDA))
                r.wait([w1, w2], timeout=30.0)
                s.wait([w1, w2], timeout=30.0)
                torch.cuda.synchronize(dev)
                assert torch.equal(dst.cpu(), src.cpu())
            finally:
                ucx.close_pair(w1, w2, ep12, ep21)
