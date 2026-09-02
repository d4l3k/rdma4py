"""torch CUDA-tensor transfer over UCX tag (host-staged).

The UCX on this host is built without CUDA support, so CUDA tensors cannot
be sent directly. Each iteration copies src (cuda) to a pinned host tensor,
sends it with tag_send_buf, receives into a pinned host tensor, and copies
into dst (cuda). Reports end-to-end tensor-to-tensor goodput.
"""

from __future__ import annotations

import argparse
import time

import ucx
import ucx.helpers as helpers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=1 << 20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--src-gpu", type=int, default=0)
    p.add_argument("--dst-gpu", type=int, default=1)
    p.add_argument("--tls", default="tcp")
    p.add_argument("--dev0", default="")
    p.add_argument("--dev1", default="")
    return p.parse_args()


def main():
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    d0, d1 = torch.device(f"cuda:{args.src_gpu}"), torch.device(f"cuda:{args.dst_gpu}")
    src = torch.arange(args.size, dtype=torch.uint8, device=d0)
    dst = torch.zeros(args.size, dtype=torch.uint8, device=d1)
    tx = torch.empty(args.size, dtype=torch.uint8, device="cpu", pin_memory=True)
    rx = torch.empty(args.size, dtype=torch.uint8, device="cpu", pin_memory=True)
    torch.cuda.synchronize()

    opts0, opts1 = {"TLS": args.tls}, {"TLS": args.tls}
    if args.dev0:
        opts0["NET_DEVICES"] = args.dev0
    if args.dev1:
        opts1["NET_DEVICES"] = args.dev1
    with ucx.Config(opts0) as cfg0, ucx.Config(opts1) as cfg1:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg0) as ctx0:
            with ucx.Context(int(ucx.Feature.TAG), config=cfg1) as ctx1:
                w0, w1 = ctx0.create_worker(), ctx1.create_worker()
                try:
                    ep = w0.connect(w1.address())
                    try:
                        tag = 1
                        for _ in range(args.warmup):
                            tx.copy_(src)
                            r = helpers.tag_recv_buf(w1, rx, tag)
                            s = helpers.tag_send_buf(ep, tx, tag)
                            r.wait([w0, w1], timeout=30.0)
                            s.wait([w0, w1], timeout=30.0)
                            dst.copy_(rx)
                            tag += 1
                        t0 = time.perf_counter_ns()
                        for _ in range(args.iters):
                            tx.copy_(src)
                            r = helpers.tag_recv_buf(w1, rx, tag)
                            s = helpers.tag_send_buf(ep, tx, tag)
                            r.wait([w0, w1], timeout=30.0)
                            s.wait([w0, w1], timeout=30.0)
                            dst.copy_(rx)
                            tag += 1
                        dt = (time.perf_counter_ns() - t0) / 1e9
                        torch.cuda.synchronize()
                        assert torch.equal(dst.cpu(), src.cpu())
                        bw = args.iters * args.size / dt
                        print(
                            f"size={args.size} tensor->tensor "
                            f"goodput={bw / 1e9:.3f} GB/s"
                        )
                    finally:
                        helpers.close_pair(w0, w1, ep)
                finally:
                    w0.close()
                    w1.close()


if __name__ == "__main__":
    main()
