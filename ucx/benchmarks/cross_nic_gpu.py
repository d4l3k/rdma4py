"""Cross-NIC / cross-GPU matrix benchmark.

For each (device-pair, TLS) cell it wires two workers pinned to different
network devices (optionally staging through two CUDA devices) and reports
latency and goodput. Cells whose NICs are not mutually routable, or whose
GPU stage lacks transport support, are skipped with a reason.
"""

from __future__ import annotations

import argparse
import itertools
import time

import ucx
import ucx.helpers as helpers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=1 << 20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument(
        "--tls", default="tcp", help="comma-separated TLS list, e.g. 'tcp,rc_x,tcp'"
    )
    p.add_argument(
        "--devices",
        default="",
        help="comma-separated NET_DEVICES to pair (default: all)",
    )
    p.add_argument(
        "--gpu-pairs",
        default="",
        help="comma-separated CUDA index pairs, e.g. '0:1,2:3'",
    )
    return p.parse_args()


def _cell(tls, dev0, dev1, size, iters, warmup):
    opts0, opts1 = {"TLS": tls}, {"TLS": tls}
    if dev0:
        opts0["NET_DEVICES"] = dev0
    if dev1:
        opts1["NET_DEVICES"] = dev1
    with ucx.Config(opts0) as cfg0, ucx.Config(opts1) as cfg1:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg0) as ctx0:
            with ucx.Context(int(ucx.Feature.TAG), config=cfg1) as ctx1:
                w0, w1 = ctx0.create_worker(), ctx1.create_worker()
                try:
                    ep01, ep10 = w0.connect(w1.address()), w1.connect(w0.address())
                    try:
                        send = bytes((i & 0xFF for i in range(size)))
                        recv = bytearray(size)
                        tag = 1
                        for _ in range(warmup):
                            r = helpers.tag_recv_buf(w1, recv, tag)
                            s = helpers.tag_send_buf(ep01, send, tag)
                            r.wait([w0, w1], timeout=30.0)
                            s.wait([w0, w1], timeout=30.0)
                            tag += 1
                        t0 = time.perf_counter_ns()
                        for _ in range(iters):
                            r = helpers.tag_recv_buf(w1, recv, tag)
                            s = helpers.tag_send_buf(ep01, send, tag)
                            r.wait([w0, w1], timeout=30.0)
                            s.wait([w0, w1], timeout=30.0)
                            tag += 1
                        dt = (time.perf_counter_ns() - t0) / 1e9
                        assert bytes(recv) == send
                        return (dt / iters * 1e6, iters * size / dt)
                    finally:
                        helpers.close_pair(w0, w1, ep01, ep10)
                finally:
                    w0.close()
                    w1.close()


def _gpu_cell(tls, gpu0, gpu1, size, iters, warmup):
    import torch

    import ucx.cuda as cudamod

    d0, d1 = torch.device(f"cuda:{gpu0}"), torch.device(f"cuda:{gpu1}")
    src = torch.arange(size, dtype=torch.uint8, device=d0)
    dst = torch.zeros(size, dtype=torch.uint8, device=d1)
    torch.cuda.synchronize(d0)
    saddr, n = cudamod.device_addr_len(src)
    daddr, _ = cudamod.device_addr_len(dst)
    with ucx.Config({"TLS": tls}) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            w0, w1 = ctx.create_worker(), ctx.create_worker()
            try:
                ep01 = w0.connect(w1.address())
                try:
                    tag = 1
                    mt = int(ucx.MemoryType.CUDA)
                    for _ in range(warmup):
                        r = w1.tag_recv_nbx(daddr, n, tag)
                        s = ep01.tag_send_nbx(saddr, n, tag, memory_type=mt)
                        r.wait([w0, w1], timeout=30.0)
                        s.wait([w0, w1], timeout=30.0)
                        tag += 1
                    t0 = time.perf_counter_ns()
                    for _ in range(iters):
                        r = w1.tag_recv_nbx(daddr, n, tag)
                        s = ep01.tag_send_nbx(saddr, n, tag, memory_type=mt)
                        r.wait([w0, w1], timeout=30.0)
                        s.wait([w0, w1], timeout=30.0)
                        tag += 1
                    dt = (time.perf_counter_ns() - t0) / 1e9
                    torch.cuda.synchronize(d1)
                    assert torch.equal(dst.cpu(), src.cpu())
                    return (dt / iters * 1e6, iters * n / dt)
                finally:
                    helpers.close_pair(w0, w1, ep01)
            finally:
                w0.close()
                w1.close()


def main():
    args = parse_args()
    tls_list = [t for t in args.tls.split(",") if t]
    print(f"{'tls':>12} {'dev0':>12} {'dev1':>12} {'lat_us':>10} {'GB/s':>8}")
    devs = args.devices.split(",") if args.devices else helpers.net_interfaces()
    devs = [d for d in devs if d]
    pairs = list(itertools.product(devs, devs)) if devs else [(None, None)]
    for tls, (d0, d1) in itertools.product(tls_list, pairs):
        try:
            lat, bw = _cell(tls, d0, d1, args.size, args.iters, args.warmup)
        except ucx.UcxError as exc:
            print(f"{tls:>12} {str(d0):>12} {str(d1):>12} " f"SKIP ({exc})", flush=True)
            continue
        print(
            f"{tls:>12} {str(d0):>12} {str(d1):>12} " f"{lat:>10.2f} {bw / 1e9:>8.3f}",
            flush=True,
        )
    for pair in (p for p in args.gpu_pairs.split(",") if p):
        try:
            g0, g1 = (int(x) for x in pair.split(":"))
            lat, bw = _gpu_cell(tls_list[0], g0, g1, args.size, args.iters, args.warmup)
        except Exception as exc:  # noqa: BLE001 - report cell as skipped
            print(f"{'gpu:' + pair:>12} {'':>12} {'':>12} SKIP ({exc})", flush=True)
            continue
        print(
            f"{'gpu:' + pair:>12} {'':>12} {'':>12} " f"{lat:>10.2f} {bw / 1e9:>8.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
