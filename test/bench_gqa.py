#!/usr/bin/env python3
"""Kernel-only GQA benchmark on one A750.

Packs one local KV group (n_q=8 Q heads) with the reference packers, then runs
`gqa_launcher` against xe_hpg/out_gqa. The number reported is device kernel time
and the effective causal QK+PV throughput; packing and the host API are excluded.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import gqa_ref as g  # noqa: E402


def bench(valid_len, S_pad, n_q, reps):
    rng = np.random.default_rng(1)
    num_wg = math.ceil(valid_len / 8)
    num_tiles = math.ceil(valid_len / 32)
    q = g.bf16_roundtrip(rng.integers(-3, 4, (n_q, S_pad, 128)).astype(np.float32))
    k = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    v = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    t0 = time.time()
    qp = g.q_plane(q, list(range(n_q)), n_q, num_wg, valid_len)
    kp = g.k_plane(k, num_tiles)
    vp = g.v_plane(v, num_tiles)
    pack_s = time.time() - t0
    with tempfile.TemporaryDirectory() as d:
        qp.tofile(d + "/q.u32")
        kp.tofile(d + "/k.u32")
        vp.tofile(d + "/v.u32")
        r = subprocess.run(
            [str(HERE / "gqa_launcher"), "--bins", str(ROOT / "xe_hpg" / "out_gqa"),
             "--q", d + "/q.u32", "--k", d + "/k.u32", "--v", d + "/v.u32",
             "--o", d + "/o.u32", "--num-wg", str(num_wg), "--valid-len", str(valid_len),
             "--reps", str(reps), "--warm", "10"],
            capture_output=True, text=True, check=True)
    line = r.stdout.strip().splitlines()[-1]
    ms = float(line.split("kernel_ms=")[1].split()[0])
    # causal QK+PV work: n_q heads, S^2/2 key-query pairs, 512 FLOP/pair
    flops = n_q * (valid_len * (valid_len + 1) / 2.0) * 512.0
    tflops = flops / (ms * 1e9)
    print(f"{line}\n  causal_work={flops/1e9:.1f} GFLOP  effective={tflops:.1f} TF/s  "
          f"host_pack={pack_s:.2f}s  num_wg={num_wg} num_tiles={num_tiles}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid-len", type=int, default=4113)
    ap.add_argument("--s-pad", type=int, default=None)
    ap.add_argument("--n-q", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    S_pad = args.s_pad if args.s_pad else math.ceil(args.valid_len / 256) * 256
    bench(args.valid_len, S_pad, args.n_q, args.reps)


if __name__ == "__main__":
    main()
