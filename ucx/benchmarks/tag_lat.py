"""Tag latency over IPv6 loopback (``::1``, ``TLS=tcp``).

Reports min/median latency per size after warmup. Best of ``--iters``.
"""

from __future__ import annotations

import argparse
import statistics
import time

import ucx
import ucx.helpers as helpers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sizes",
        default="8,64,256,1024,4096,16384,65536",
        help="comma-separated message sizes in bytes",
    )
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tls", default="tcp")
    return p.parse_args()


def measure(ep, w_local, w_remote, size, iters, warmup):
    send = bytes((i & 0xFF for i in range(size)))
    recv = bytearray(size)
    tag = 1
    for _ in range(warmup):
        r = helpers.tag_recv_buf(w_remote, recv, tag)
        s = helpers.tag_send_buf(ep, send, tag)
        r.wait([w_local, w_remote])
        s.wait([w_local, w_remote])
        tag += 1
    samples = []
    for _ in range(iters):
        r = helpers.tag_recv_buf(w_remote, recv, tag)
        t0 = time.perf_counter_ns()
        s = helpers.tag_send_buf(ep, send, tag)
        r.wait([w_local, w_remote])
        t1 = time.perf_counter_ns()
        s.wait([w_local, w_remote])
        samples.append((t1 - t0) / 1e3)
        tag += 1
    assert bytes(recv) == send
    return min(samples), statistics.median(samples)


def main():
    args = parse_args()
    if not helpers.ipv6_loopback_available():
        raise SystemExit("no IPv6 loopback (::1) on this host")
    sizes = [int(x) for x in args.sizes.split(",")]
    with helpers.loopback_config(args.tls) as cfg:
        with ucx.Context(int(ucx.Feature.TAG), config=cfg) as ctx:
            w1, w2, ep12, _ep21 = helpers.connect_pair(ctx)
            try:
                print(f"{'size':>10} {'min_us':>10} {'median_us':>10}")
                for size in sizes:
                    lo, med = measure(ep12, w1, w2, size, args.iters, args.warmup)
                    print(f"{size:>10} {lo:>10.3f} {med:>10.3f}", flush=True)
            finally:
                helpers.close_pair(w1, w2, ep12, _ep21)


if __name__ == "__main__":
    main()
