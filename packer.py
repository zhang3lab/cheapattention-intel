#!/usr/bin/env python3
"""Input layout packer and fp64 reference for the bf16 D=128 attention kernel.

Two input contracts are supported:

* ``raw``  -- what the Ulysses all-to-all lands: one buffer per tensor in
  ``[head][d][seq]`` bf16 order (head-major, d next, sequence innermost).
* ``kv``   -- the kernel's per-tile operand planes (K: 1024 x 8 KiB, V: 1024 x 8 KiB) and
  the panel-formatted Q plane (16 KiB per 64-query block).

Layouts (all bf16 inputs, packed in pairs of adjacent keys/d-values into dwords):

* K tile: ``[part 2][k16 8][2][2][32 dwords]`` (pack(K,2), last two axes swapped)
* V tile: ``[part 4][k16 2][4][2][4][16]`` (pack(V,4), axis 4/5 swapped)
* Q panel: ``[k16 8][query-block 8][64 dwords]`` with the owner phase rotation
  ``(0xE4 >> 2*(qb%4)) & 3``

The current D64 kernels (`xe_hpg/out_d64`) keep these D128 plane formats and expect the
64-wide heads to be zero-padded to 128; ``pad_d64_to_d128`` is the input adapter.
"""
from __future__ import annotations

import numpy as np

D = 128          # head dim
BN = 32          # keys per tile
BM = 64          # queries per workgroup
PHASE_OWNER = 0xE4


def packed_rows(x: np.ndarray) -> np.ndarray:
    """Pair adjacent bf16 values into one dword (little end first)."""
    bits = x.astype(np.float32).view(np.uint32) >> 16
    return bits[..., ::2] | (bits[..., 1::2] << 16)


# --------------------------------------------------------------------------------------
# K: per-tile [partition 2][k16 8][2][2][32 dwords], i.e. pack(K,2) with the last two axes
# swapped (the kernel reads K with a transposed d32x64t block message).
# --------------------------------------------------------------------------------------
def k_tiles(km: np.ndarray) -> np.ndarray:
    """km: [tiles, 32 keys, 128 d] -> [tiles*2048] uint32 of the kernel's K plane."""
    tiles = km.shape[0]
    assert km.shape == (tiles, BN, D), km.shape
    parts = km.reshape(tiles, 2, BN // 16, 2, 4, D // 16, 16)
    words = packed_rows(parts.transpose(0, 1, 5, 2, 3, 4, 6))
    assert words.shape == (tiles, 2, 8, 2, 2, 4, 8), words.shape
    return np.ascontiguousarray(words.reshape(tiles, 2, 8, 2, 2, 32).swapaxes(3, 4)).ravel()


# --------------------------------------------------------------------------------------
# V: per-tile [partition 4][k16 2][4][2][4][16] (pack(V,4)), last-but-one axis swapped.
# --------------------------------------------------------------------------------------
def v_tiles(vm: np.ndarray) -> np.ndarray:
    """vm: [tiles, 128 d, 32 keys] -> [tiles*2048] uint32 of the kernel's V plane."""
    tiles = vm.shape[0]
    assert vm.shape == (tiles, D, BN), vm.shape
    parts = vm.reshape(tiles, 4, D // 32, 2, 4, BN // 16, 16)
    words = packed_rows(parts.transpose(0, 1, 5, 2, 3, 4, 6))
    assert words.shape == (tiles, 4, 2, 4, 2, 4, 8), words.shape
    return np.ascontiguousarray(words.reshape(tiles, 4, 2, 2, 2, 2, 32).swapaxes(4, 5)).ravel()


# --------------------------------------------------------------------------------------
# Q: panel format, [k16 8][query-block 8][64 dwords] = 16 KiB per 64 queries.
# --------------------------------------------------------------------------------------
def q_panels(qm: np.ndarray) -> np.ndarray:
    """qm: [64 queries, 128 d] -> [4096] uint32 (16 KiB panel block)."""
    assert qm.shape == (BM, D), qm.shape
    result = np.empty((8, 8, 64), np.uint32)
    for kb in range(8):
        for qb in range(8):
            words = packed_rows(qm[qb * 8:qb * 8 + 8, kb * 16:kb * 16 + 16]).T
            panel = result[kb, qb]
            phase = (PHASE_OWNER >> (2 * (qb % 4))) & 3
            view = panel.reshape(4, 8, 2)
            for j in range(4):
                view[j ^ phase] = words[2 * j:2 * j + 2].T
    return result.ravel()


# --------------------------------------------------------------------------------------
# D64 padded-D128 input contract (shipped D64 mode)
# --------------------------------------------------------------------------------------
def pad_d64_to_d128(x: np.ndarray) -> np.ndarray:
    """[head][64][seq] bf16-valued -> [head][128][seq], upper 64 d zero-padded.

    The current D64 kernels are the D128 kernels with the zero upper half skipped, so
    they consume the same D128 planes. A native D64 layout is a future TODO.
    """
    assert x.shape[1] == D // 2, x.shape
    out = np.zeros((x.shape[0], D, x.shape[2]), dtype=np.float32)
    out[:, :D // 2] = x
    return out


# --------------------------------------------------------------------------------------
# A2A raw -> kernel planes
# --------------------------------------------------------------------------------------
def from_raw(k_raw: np.ndarray, v_raw: np.ndarray, q_raw: np.ndarray, blocks: int | None = None):
    """raw tensors are [head][d][seq] bf16-valued int16/float32.

    Returns (q_plane, k_plane, v_plane) as uint32 arrays ready for the launcher.
    """
    heads, d, seq = k_raw.shape
    assert d == D and seq % BN == 0, (d, seq)
    tiles = seq // BN
    k_tiles_all = np.empty((heads * tiles * 2048,), np.uint32)
    v_tiles_all = np.empty((heads * tiles * 2048,), np.uint32)
    for h in range(heads):
        km = np.ascontiguousarray(np.transpose(k_raw[h], (1, 0)))          # [seq, d]
        vm = np.ascontiguousarray(v_raw[h])                                # [d, seq]
        km = km.reshape(tiles, BN, D)
        vm = np.stack([vm[:, t * BN:(t + 1) * BN] for t in range(tiles)])
        k_tiles_all[h * tiles * 2048:(h + 1) * tiles * 2048] = k_tiles(km)
        v_tiles_all[h * tiles * 2048:(h + 1) * tiles * 2048] = v_tiles(vm)
    q_blocks = seq // BM if blocks is None else blocks
    q_plane = np.empty((heads * q_blocks * 4096,), np.uint32)
    for h in range(heads):
        for b in range(q_blocks):
            # Q is [seq, d] after the projection; the A2A lands it as [d][seq].
            qm = np.ascontiguousarray(q_raw[h][:, b * BM:(b + 1) * BM].T)
            q_plane[(h * q_blocks + b) * 4096:(h * q_blocks + b + 1) * 4096] = q_panels(qm)
    return q_plane, k_tiles_all, v_tiles_all


# --------------------------------------------------------------------------------------
# fp64 dense reference for one 64-query block against the whole key sequence
# --------------------------------------------------------------------------------------
def fp64_reference(k_raw: np.ndarray, v_raw: np.ndarray, q_raw: np.ndarray, block: int = 0,
                   chunk: int = 2048) -> np.ndarray:
    """[64 queries, 128 d] fp64 attention for one query block of one head."""
    k = np.ascontiguousarray(np.transpose(k_raw[0], (1, 0))).astype(np.float64)   # [seq, d]
    v = v_raw[0].astype(np.float64)                                              # [d, seq]
    q = np.ascontiguousarray(q_raw[0][:, block * BM:(block + 1) * BM].T).astype(np.float64)
    scale = np.log2(np.e) / np.sqrt(D)          # the kernel works in exp2 units
    top = -np.inf
    # Two passes: a stable global max, then the numerator/denominator.
    for s in range(0, k.shape[0], chunk):
        top = max(top, float(((k[s:s + chunk] @ q.T) * scale).max()))
    numer = np.zeros((D, BM))
    denom = np.zeros((BM,))
    for s in range(0, k.shape[0], chunk):
        score = (k[s:s + chunk] @ q.T) * scale - top
        p = np.exp2(score)
        numer += v[:, s:s + chunk] @ p
        denom += p.sum(axis=0)
    return numer / np.maximum(denom, 1e-300)
