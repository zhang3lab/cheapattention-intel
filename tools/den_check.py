#!/usr/bin/env python3
"""ABI self-check for the split-attention `den` export (xe_hpg/gen_prod.cpp).

The split scheme runs every key segment as an independent `first` dispatch and then
reduces the slots as

    O[t][d] = sum_j alpha_j numer_j[t][d] / sum_j alpha_j den_j[t]

with `numer` the raw fp32 O checkpoint and `den` the raw per-token softmax denominator.
This script checks the two properties that reduce depends on, on one full-range dispatch
(the `--single` hook in the release launcher):

  1. `den[token]` is the softmax denominator the kernel actually used, by comparison with
     an independent fp64 reference;
  2. `state` (the raw fp32 numerator checkpoint) divided by `den` reproduces the `whole`
     bf16 output - the "combine(1 slot) == whole" gate.

`--d64` runs the same checks on 64-wide heads zero-padded into the D128 planes, using
`xe_hpg/out_d64` (the shipped padded-D128 D64 mode). The reference keeps the D128
score scale, matching that kernel.

Usage: python3 tools/den_check.py --seq 2048
       python3 tools/den_check.py --d64 --seq 2048
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import packer  # noqa: E402

# xe_hpg/gen_prod.cpp: scoreScale = 0.12751743f (log2(e)/sqrt(128) rounded to fp32)
SCALE = np.float32(0.12751743)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 round-to-nearest-even, as the kernel's `mov.bf` epilogue."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rne = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16
    return rne.astype(np.uint16)


def fp64_denominator(k_raw: np.ndarray, q_raw: np.ndarray, blocks: int,
                     first_key: int = 0, n_keys: int | None = None) -> np.ndarray:
    """[blocks*64] fp64 softmax denominator over the keys [first_key, first_key+n_keys)."""
    k = np.ascontiguousarray(np.transpose(k_raw[0], (1, 0))).astype(np.float64)  # [seq, d]
    k = k[first_key:] if n_keys is None else k[first_key:first_key + n_keys]
    scale = np.log2(np.e) / np.sqrt(packer.D)
    den = np.empty(blocks * packer.BM, np.float64)
    for b in range(blocks):
        q = np.ascontiguousarray(q_raw[0][:, b * packer.BM:(b + 1) * packer.BM].T).astype(np.float64)
        score = (k @ q.T) * scale
        den[b * packer.BM:(b + 1) * packer.BM] = np.exp2(score - score.max(axis=0)).sum(axis=0)
    return den


def decode_state(state: np.ndarray, blocks: int) -> np.ndarray:
    """fp32 O checkpoint -> [blocks, 64 tokens, 128 d] raw numerator.

    xe_hpg/gen_prod.cpp: state[wg][sg][group 0..7][lane 0..7][8 dwords], 2048 B per SG,
    token = wg*64 + (sg%4)*16 + e*8 + lane and d = (sg/4)*32 + b*8 + g with
    (b, e) = (group/2, group%2).
    """
    st = state.reshape(blocks, 16, 8, 8, 8)  # [wg][sg][group][lane][g]
    numer = np.zeros((blocks, packer.BM, packer.D), np.float32)
    lanes = np.arange(8)
    for sg in range(16):
        g = sg % 4
        dchunk = (sg // 4) * 32
        for group in range(8):
            b, e = divmod(group, 2)
            tok = g * 16 + e * 8 + lanes
            d = dchunk + b * 8 + np.arange(8)
            numer[:, tok[:, None], d[None, :]] = st[:, sg, group, :, :]
    return numer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('/tmp/dencheck_abi'))
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=20261128)
    ap.add_argument('--mode', choices=('int', 'normal'), default='int')
    ap.add_argument('--d64', action='store_true',
                    help='zero-pad 64-wide heads into the D128 planes')
    ap.add_argument('--bins', default=None)
    ap.add_argument('--launcher', default=str(ROOT / 'launcher'))
    # Optional extra check of one split slot's segment-local denominator.
    ap.add_argument('--partial-seg-tiles', type=int, default=0)
    ap.add_argument('--partial-first-tile', type=int, default=0)
    args = ap.parse_args()
    if args.bins is None:
        args.bins = str(ROOT / 'xe_hpg' / ('out_d64' if args.d64 else 'out'))
    args.out.mkdir(parents=True, exist_ok=True)
    blocks = args.seq // packer.BM
    assert args.seq % packer.BM == 0

    rng = np.random.default_rng(args.seed)
    if args.mode == 'int':
        gen = lambda shape: rng.integers(-3, 4, shape, dtype=np.int16).astype(np.float32)
    else:
        gen = lambda shape: rng.standard_normal(shape, dtype=np.float32)
    if args.d64:
        half = packer.D // 2
        q_raw = packer.pad_d64_to_d128(gen((1, half, args.seq)))
        k_raw = packer.pad_d64_to_d128(gen((1, half, args.seq)))
        v_raw = packer.pad_d64_to_d128(gen((1, half, args.seq)))
    else:
        q_raw, k_raw, v_raw = gen((1, packer.D, args.seq)), gen((1, packer.D, args.seq)), gen((1, packer.D, args.seq))

    def to_bf16(x):
        u = np.ascontiguousarray(x, np.float32).view(np.uint32)
        return (((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32))

    q_raw, k_raw, v_raw = to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw)
    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    q_plane.tofile(args.out / 'q.u32')
    k_plane.tofile(args.out / 'k.u32')
    v_plane.tofile(args.out / 'v.u32')

    common = [args.launcher, '--bins', args.bins,
              '--q', str(args.out / 'q.u32'), '--k', str(args.out / 'k.u32'),
              '--v', str(args.out / 'v.u32'), '--blocks', str(blocks),
              '--tiles', str(args.seq // packer.BN)]
    runs = {}
    for variant, extra in (
            ('whole', ['--o', str(args.out / 'o_whole.bin')]),
            ('first', ['--state-out', str(args.out / 'state.f32'),
                       '--den-out', str(args.out / 'den.f32')])):
        cmd = common + ['--single', variant] + extra
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode:
            print(run.stdout, file=sys.stderr)
            print(run.stderr, file=sys.stderr)
            return 1
        runs[variant] = run.stdout.strip().splitlines()[-1]

    o_whole = np.fromfile(args.out / 'o_whole.bin', dtype=np.uint16)
    state = np.fromfile(args.out / 'state.f32', dtype=np.float32)
    den = np.fromfile(args.out / 'den.f32', dtype=np.float32)
    assert o_whole.size == blocks * packer.BM * packer.D, o_whole.size
    assert state.size == blocks * 16 * 512, state.size
    assert den.size == blocks * packer.BM, den.size

    # (1) den vs the independent fp64 reference.
    den_ref = fp64_denominator(k_raw, q_raw, blocks)
    rel = np.abs(den.astype(np.float64) - den_ref) / den_ref
    den_stats = dict(max_rel=float(rel.max()), mean_rel=float(rel.mean()),
                     den_min=float(den.min()), den_max=float(den.max()))

    # (1b) one split slot: `first` over a sub-range must export that segment's own
    # denominator (same max/rescale as its numer checkpoint), not the full one.
    den_partial = None
    if args.partial_seg_tiles > 0:
        n_keys = args.partial_seg_tiles * packer.BN
        first_key = args.partial_first_tile * packer.BN
        cmd = common + ['--single', 'first', '--seg-tiles', str(args.partial_seg_tiles),
                        '--first-tile', str(args.partial_first_tile),
                        '--den-out', str(args.out / 'den_partial.f32')]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode:
            print(run.stdout, file=sys.stderr)
            print(run.stderr, file=sys.stderr)
            return 1
        den_p = np.fromfile(args.out / 'den_partial.f32', dtype=np.float32)
        ref_p = fp64_denominator(k_raw, q_raw, blocks, first_key=first_key, n_keys=n_keys)
        rel_p = np.abs(den_p.astype(np.float64) - ref_p) / ref_p
        den_partial = dict(seg_tiles=args.partial_seg_tiles, first_tile=args.partial_first_tile,
                           max_rel=float(rel_p.max()), mean_rel=float(rel_p.mean()))

    # (2) numer / max(1, den) vs the whole kernel's bf16 output.
    numer = decode_state(state, blocks)
    inv = (np.float32(1.0) / np.maximum(den, np.float32(1.0))).reshape(blocks, packer.BM)
    pred = numer * inv[:, :, None]
    pred_bits = bf16_bits(pred).ravel()
    got_bits = o_whole.reshape(-1)
    same = pred_bits == got_bits
    ulp = np.abs(pred_bits.astype(np.int32) - got_bits.astype(np.int32))
    # bf16 has 8 mantissa bits: 1 ULP of a value is a step of 2^-8 relative.
    pred_f = pred.astype(np.float64).ravel()
    got_f = (got_bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    rel_o = np.abs(pred_f - got_f) / np.maximum(np.abs(got_f), 1e-30)
    o_stats = dict(bitwise_fraction=float(same.mean()),
                   max_ulp=int(ulp.max()),
                   ulp_mean=float(ulp.mean()),
                   max_rel=float(rel_o.max()))

    ok = den_stats['max_rel'] < 1e-4 and o_stats['bitwise_fraction'] > 0.999 and o_stats['max_ulp'] <= 2
    if den_partial is not None:
        ok = ok and den_partial['max_rel'] < 1e-4
    summary = dict(status='passed' if ok else 'failed', seq=args.seq, blocks=blocks,
                   d64=args.d64, bins=args.bins, den=den_stats, o=o_stats, dispatch=runs)
    if den_partial is not None:
        summary['den_partial'] = den_partial
    print(json.dumps(summary, indent=2))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
