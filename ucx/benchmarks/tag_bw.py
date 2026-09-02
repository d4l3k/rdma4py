"""Tag bandwidth over IPv6 loopback (``::1``, ``TLS=tcp``).

Pipelined sends at fixed depth; reports best goodput after warmup.
"""

from __future__ import annotations

import argparse
import time

import ucx
import ucx.helpers as helpers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=1 << 20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--tls", default="tcp")
    return p.parse_args()


def measure(ep, w_local, w_remote, size, iters, warmup, depth):
    send = bytes((i & 0xFF for i in range(size)))
    pages = [bytearray(size) for _ in range(depth)]
    tag = 1

    def burst(n):
        nonlocal tag
        reqs = []
        for _ in range(n):
            for buf in pages:
                reqs.append((helpers.tag_recv_buf(w_remote, buf, tag), tag))
                tag += 1
        for _, t in reqs:
            s = helpers.tag_send_buf(ep, send, t)
            s.wait([w_local, w_remote])
        for r, _ in reqs:
            r.wait([w_local, w_remote])

    burst(warmup)
    t0 = time.perf_counter_ns()
    burst(iters)
    dt = (time.perf_counter_ns() - t0) / 1e9
    total = iters * depth * size
    assert bytes(pages[0]) == send
    return total / dt


def main():
    args = parse_args()
    if not helpers.ipv6_loopback_available():
        raise SystemExit("no IPv6 loopback (::1) on this host")
    with helpers.loopback_config(args.tls) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            w1, w2, ep12, _ep21 = helpers.connect_pair(ctx)
            try:
                bw = measure(
                    ep12, w1, w2, args.size, args.iters, args.warmup, args.depth
                )
                print(
                    f"size={args.size} depth={args.depth} "
                    f"goodput={bw / 1e9:.3f} GB/s"
                )
            finally:
                helpers.close_pair(w1, w2, ep12, _ep21)


if __name__ == "__main__":
    main()
