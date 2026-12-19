#!/usr/bin/env python3
"""Kernel-side acceptance: `whole` vs the segmented scheme.

One head of H3-shaped data is packed with `packer.py`; the release launcher then runs

  * `--segments 1`  -> `prod_whole_def.bin` over all n = seq/32 tiles, and
  * `--segments K`  -> first/middle/last checkpoint chain over K segments of n/K tiles,

on the same input, and the bf16 O planes are compared. The retired 10-bit `phasecode`
mask used to alias every tile >= 1024 and every non-power-of-two segment length; the
current ABI wraps with an explicit `tile mod n`, so both paths must be bit-identical.

`--heads N` repeats the same one-head planes across N sub-buffer views, which is the
56-head / S = 65,536 gate without generating 56 heads of random data.

`--d64` does the same on 64-wide heads zero-padded into the D128 planes, using
`xe_hpg/out_d64` (the shipped padded-D128 D64 mode).

Usage:
  python3 tools/whole_split_check.py --seq 65536 --segments 4 --heads 56
  python3 tools/whole_split_check.py --seq 61056 --segments 4     # n = 477, not 2^k
  python3 tools/whole_split_check.py --d64 --seq 2048 --segments 4
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import packer  # noqa: E402


def bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return (((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32))


def run_launcher(args: list[str], o_path: Path) -> dict:
    cmd = args + ['--o', str(o_path)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode:
        print(' '.join(cmd), file=sys.stderr)
        print(run.stdout, file=sys.stderr)
        print(run.stderr, file=sys.stderr)
        raise SystemExit(1)
    m = re.search(r'per_head_ms median=([\d.]+)', run.stdout)
    return {'ms_per_head': float(m.group(1)) if m else None,
            'o_bytes': o_path.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('/tmp/attn_whole_split'))
    ap.add_argument('--seq', type=int, default=65536)
    ap.add_argument('--segments', type=int, default=4)
    ap.add_argument('--heads', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261211)
    ap.add_argument('--mode', choices=('int', 'normal'), default='int')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--warm', type=int, default=1)
    ap.add_argument('--max-ulp', type=int, default=2)
    ap.add_argument('--d64', action='store_true',
                    help='zero-pad 64-wide heads into the D128 planes')
    ap.add_argument('--bins', default=None)
    ap.add_argument('--launcher', default=str(ROOT / 'launcher'))
    args = ap.parse_args()
    if args.bins is None:
        args.bins = str(ROOT / 'xe_hpg' / ('out_d64' if args.d64 else 'out'))

    if args.seq % packer.BN or args.seq % packer.BM:
        print(f'seq {args.seq} must be a multiple of {packer.BN} (tile) and {packer.BM} (block)',
              file=sys.stderr)
        return 1
    tiles = args.seq // packer.BN
    blocks = args.seq // packer.BM
    if tiles % args.segments or tiles // args.segments > 0xffff:
        print(f'{tiles} tiles do not split into {args.segments} equal 16-bit segments',
              file=sys.stderr)
        return 1
    seg_tiles = tiles // args.segments
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    if args.mode == 'int':
        gen = lambda shape: rng.integers(-3, 4, shape, dtype=np.int16).astype(np.float32)
    else:
        gen = lambda shape: rng.standard_normal(shape, dtype=np.float32)
    if args.d64:
        half = packer.D // 2
        q_raw = bf16(packer.pad_d64_to_d128(gen((1, half, args.seq))))
        k_raw = bf16(packer.pad_d64_to_d128(gen((1, half, args.seq))))
        v_raw = bf16(packer.pad_d64_to_d128(gen((1, half, args.seq))))
    else:
        q_raw, k_raw, v_raw = bf16(gen((1, packer.D, args.seq))), \
            bf16(gen((1, packer.D, args.seq))), bf16(gen((1, packer.D, args.seq)))
    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    for name, plane in (('q', q_plane), ('k', k_plane), ('v', v_plane)):
        plane.tofile(args.out / f'{name}.u32')

    common = [args.launcher, '--bins', args.bins,
              '--q', str(args.out / 'q.u32'), '--k', str(args.out / 'k.u32'),
              '--v', str(args.out / 'v.u32'), '--blocks', str(blocks),
              '--tiles', str(tiles), '--heads', str(args.heads),
              '--reps', str(args.reps), '--warm', str(args.warm)]
    whole = run_launcher(common + ['--segments', '1'], args.out / 'o_whole.bin')
    split = run_launcher(common + ['--segments', str(args.segments)], args.out / 'o_split.bin')

    o_whole = np.fromfile(args.out / 'o_whole.bin', dtype=np.uint16).astype(np.int32)
    o_split = np.fromfile(args.out / 'o_split.bin', dtype=np.uint16).astype(np.int32)
    if o_whole.size != o_split.size:
        print(f'output size mismatch: {o_whole.size} vs {o_split.size}', file=sys.stderr)
        return 1
    diff = np.abs(o_whole - o_split)
    max_ulp = int(diff.max()) if diff.size else 0
    summary = dict(status='passed' if max_ulp <= args.max_ulp else 'failed',
                   seq=args.seq, tiles=tiles, segment_tiles=seg_tiles,
                   segments=args.segments, heads=args.heads, d64=args.d64,
                   differing_values=int((diff > 0).sum()), values=int(diff.size),
                   max_ulp=max_ulp, gate_ulp=args.max_ulp,
                   whole=whole, split=split)
    print(json.dumps(summary, indent=2))
    return 0 if summary['status'] == 'passed' else 2


if __name__ == '__main__':
    sys.exit(main())
