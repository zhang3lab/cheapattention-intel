#!/usr/bin/env python3
"""End-to-end acceptance on real-shaped data.

Builds one head of H3-shaped attention (seq = 32768, d = 128, 64 queries per workgroup,
no causal mask) in the A2A `[head][d][seq]` layout, packs it with `packer.py`, runs the
release launcher against the Xe-HPG binaries in `xe_hpg/out`, and compares the bf16 O
plane with an independent fp64 reference for a sample of query blocks.

`--d64` builds 64-wide heads zero-padded to the D128 planes and runs `xe_hpg/out_d64`.
That is the shipped padded-D128 D64 mode: the score scale and plane layout are still
D128, so the reference is the D128 reference with the upper half zero. The same data is
also run through the D128 binaries and the two O planes must be bit-identical. A native
D64 kernel (own layout/scale) is tracked in `TODO.md`.

Tolerance: bf16 RNE of v has |dv| <= 2^-9 |v|, and the kernel accumulates in fp32 over
32768 keys, so the acceptance band is 2e-3 + 6e-3|v| (measured max is reported as well).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import packer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('/tmp/prodreal'))
    ap.add_argument('--seq', type=int, default=32768)
    ap.add_argument('--heads', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261128)
    ap.add_argument('--mode', choices=('int', 'normal'), default='int')
    ap.add_argument('--segments', type=int, default=4)
    ap.add_argument('--reps', type=int, default=6)
    ap.add_argument('--blocks-to-check', type=int, default=4)
    ap.add_argument('--d64', action='store_true',
                    help='zero-pad 64-wide heads into the D128 planes and use xe_hpg/out_d64')
    ap.add_argument('--bins', type=Path, default=None,
                    help='override the kernel directory (default: xe_hpg/out or out_d64)')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    if args.mode == 'int':
        gen = lambda shape: rng.integers(-3, 4, shape, dtype=np.int16).astype(np.float32)
    else:
        gen = lambda shape: rng.standard_normal(shape, dtype=np.float32)
    if args.d64:
        half = packer.D // 2
        q_raw = packer.pad_d64_to_d128(gen((args.heads, half, args.seq)))
        k_raw = packer.pad_d64_to_d128(gen((args.heads, half, args.seq)))
        v_raw = packer.pad_d64_to_d128(gen((args.heads, half, args.seq)))
    else:
        q_raw = gen((args.heads, packer.D, args.seq))
        k_raw = gen((args.heads, packer.D, args.seq))
        v_raw = gen((args.heads, packer.D, args.seq))
    # bf16 is the production input precision
    def to_bf16(x):
        u = np.ascontiguousarray(x, np.float32).view(np.uint32)
        return (((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32))
    q_raw, k_raw, v_raw = to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw)

    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    q_plane.tofile(args.out / 'q.u32')
    k_plane.tofile(args.out / 'k.u32')
    v_plane.tofile(args.out / 'v.u32')

    bins = args.bins or (ROOT / 'xe_hpg' / ('out_d64' if args.d64 else 'out'))
    cmd = [str(ROOT / 'launcher'), '--bins', str(bins), '--prefix', 'prod_', '--ck', 'uc',
           '--q', str(args.out / 'q.u32'), '--k', str(args.out / 'k.u32'),
           '--v', str(args.out / 'v.u32'), '--blocks', str(args.seq // packer.BM),
           '--tiles', str(args.seq // packer.BN), '--segments', str(args.segments),
           '--heads', str(args.heads), '--reps', str(args.reps),
           '--o', str(args.out / 'o.bin')]
    run = subprocess.run(cmd, capture_output=True, text=True)
    print(run.stdout)
    if run.returncode:
        print(run.stderr, file=sys.stderr)
        return 1

    o = np.fromfile(args.out / 'o.bin', dtype=np.uint16).reshape(args.heads, -1, packer.BM, packer.D)
    got_all = (o[0].astype(np.uint32) << 16).view(np.float32)

    d128_equiv = None
    if args.d64:
        # Current D64 is the padded-D128 kernel, so it must reproduce D128 bit for bit on
        # the same (zero-padded) planes.
        o_d128 = args.out / 'o_d128.bin'
        cmd_d128 = list(cmd)
        cmd_d128[cmd_d128.index('--bins') + 1] = str(ROOT / 'xe_hpg' / 'out')
        cmd_d128[cmd_d128.index('--o') + 1] = str(o_d128)
        run_d128 = subprocess.run(cmd_d128, capture_output=True, text=True)
        if run_d128.returncode:
            print(run_d128.stdout)
            print(run_d128.stderr, file=sys.stderr)
            return 1
        a = np.fromfile(args.out / 'o.bin', dtype=np.uint16)
        b = np.fromfile(o_d128, dtype=np.uint16)
        d128_equiv = dict(values=int(a.size), differing_values=int((a != b).sum()),
                          bitwise_equal=bool(np.array_equal(a, b)))
    blocks = sorted(set([0, 1, args.blocks_to_check, got_all.shape[0] // 2, got_all.shape[0] - 1]))
    checks = []
    for b in blocks:
        ref = packer.fp64_reference(k_raw, v_raw, q_raw, block=b)[:, :].T  # [64 q][128 d]
        got = got_all[b]
        diff = got.astype(np.float64) - ref
        band = 2e-3 + 6e-3 * np.abs(ref)
        checks.append(dict(block=int(b), max_abs=float(np.abs(diff).max()),
                           rms=float(np.sqrt((diff ** 2).mean())),
                           max_rel=float((np.abs(diff) / np.maximum(np.abs(ref), 1e-6)).max()),
                           outside_band=int((np.abs(diff) > band).sum()),
                           ref_absmax=float(np.abs(ref).max())))
    ok = all(c['outside_band'] == 0 for c in checks)
    if d128_equiv is not None:
        ok = ok and d128_equiv['bitwise_equal']
    out = dict(status='passed' if ok else 'failed', segments=args.segments,
               seq=args.seq, mode=args.mode, d64=args.d64, bins=str(bins), checks=checks)
    if d128_equiv is not None:
        out['d128_equiv'] = d128_equiv
    print(json.dumps(out, indent=2))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
