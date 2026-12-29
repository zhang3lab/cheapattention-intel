#!/usr/bin/env python3
"""GQA layout packers and references (SPEC_gqa_attention.md, v1).

The GQA kernel keeps the H3 production plane/tile formats. The only difference is
the 64-row block order: row = head_slot * 8 + token. One workgroup therefore owns
8 query tokens against up to 8 Q-head slots that share one KV-group plane.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import packer

D = packer.D
BN = packer.BN
BM = packer.BM
Q_HEAD_GROUP = 8
TOKENS_PER_WG = 8


def bf16_rne(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 round-to-nearest-even, returned as uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rne = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16
    return rne.astype(np.uint16)


def bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 RNE -> fp32 (the value the BF16 MMA actually consumes)."""
    return (np.ascontiguousarray(bf16_rne(x), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def q_plane(q_heads: np.ndarray, q_local, n_q: int, num_wg: int, valid_len: int) -> np.ndarray:
    """Q[Qc][S][128] -> panel plane for `num_wg` workgroups [num_wg*4096] uint32.

    Rows of each 64-query block are head_slot*8 + token. Head slots >= n_q and tokens
    >= valid_len are zero so the kernel never sees stale/garbage query rows.
    """
    assert q_heads.ndim == 3 and q_heads.shape[2] == D and q_heads.shape[1] >= valid_len
    plane = np.empty(num_wg * 4096, np.uint32)
    for wg in range(num_wg):
        mat = np.zeros((BM, D), np.float32)
        for h in range(Q_HEAD_GROUP):
            if h >= n_q:
                continue
            for t in range(TOKENS_PER_WG):
                i = wg * TOKENS_PER_WG + t
                if i < valid_len:
                    mat[h * TOKENS_PER_WG + t] = q_heads[int(q_local[h]), i]
        plane[wg * 4096:(wg + 1) * 4096] = packer.q_panels(mat)
    return plane


def k_plane(k_group: np.ndarray, num_tiles: int) -> np.ndarray:
    """K[S_pad][128] -> per-tile K plane [num_tiles*2048] uint32."""
    km = np.ascontiguousarray(k_group[:num_tiles * BN]).reshape(num_tiles, BN, D)
    return packer.k_tiles(km)


def v_plane(v_group: np.ndarray, num_tiles: int) -> np.ndarray:
    """V[S_pad][128] -> per-tile V plane [num_tiles*2048] uint32."""
    vm = np.stack([np.ascontiguousarray(v_group[t * BN:(t + 1) * BN].T)
                   for t in range(num_tiles)])
    return packer.v_tiles(vm)


def _bf16_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return bf16_roundtrip(a).astype(np.float64) @ bf16_roundtrip(b).astype(np.float64)


def reference_online(q_heads, k_group, v_group, q_local, n_q, valid_len,
                     num_tiles: int, use_bf16_p: bool = True) -> np.ndarray:
    """Emulate the tile-wise online softmax of the GQA kernel.

    Returns [n_q][S][128] fp64 for the valid rows (padded rows are left zero). This is
    the expected kernel path: unnormalised P is cast to BF16, the denominator stays
    FP32, and each 32-key tile updates the running max with an FP32 rescale.
    """
    scale = np.log2(np.e) / np.sqrt(D)
    s_pad = num_tiles * BN
    out = np.zeros((n_q, s_pad, D), np.float64)
    for h in range(n_q):
        q = q_heads[int(q_local[h]), :valid_len].astype(np.float64)
        k = k_group[:valid_len].astype(np.float64)
        v = v_group[:valid_len].astype(np.float64)
        score = q @ k.T * scale
        m = np.full(valid_len, -1e30, np.float64)
        l = np.zeros(valid_len, np.float64)
        numer = np.zeros((valid_len, D), np.float64)
        for t in range(num_tiles):
            lo, hi = t * BN, min((t + 1) * BN, valid_len)
            if lo >= hi:
                break
            st = score[:, lo:hi]
            # causal mask: valid key j <= query i
            allowed = np.arange(lo, hi)[None, :] <= np.arange(valid_len)[:, None]
            st = np.where(allowed, st, -np.inf)
            local = st.max(axis=1)
            new = np.maximum(m, local)
            alpha = np.exp2(m - new)
            p = np.exp2(st - new[:, None])
            p = np.where(allowed, p, 0.0)
            den = p.sum(axis=1)
            pv = p
            if use_bf16_p:
                pv = bf16_roundtrip(p).astype(np.float64)
            numer = numer * alpha[:, None] + pv @ v[lo:hi]
            l = l * alpha + den
            m = new
        out[h, :valid_len] = numer / np.maximum(l, 1e-300)[:, None]
    return out


def reference_fp32(q_heads, k_group, v_group, q_local, n_q, valid_len,
                   num_tiles: int) -> np.ndarray:
    """True FP32 softmax reference (no BF16 probability cast)."""
    scale = 1.0 / np.sqrt(D)
    s_pad = num_tiles * BN
    out = np.zeros((n_q, s_pad, D), np.float64)
    for h in range(n_q):
        q = q_heads[int(q_local[h]), :valid_len].astype(np.float64)
        k = k_group[:valid_len].astype(np.float64)
        v = v_group[:valid_len].astype(np.float64)
        score = q @ k.T * scale
        allowed = np.arange(valid_len)[None, :] <= np.arange(valid_len)[:, None]
        score = np.where(allowed, score, -np.inf)
        top = score.max(axis=1, keepdims=True)
        p = np.exp(score - top)
        out[h, :valid_len] = (p @ v) / p.sum(axis=1, keepdims=True)
    return out


def reference_hf(q_heads, k_group, v_group, q_local, n_q, valid_len,
                 num_tiles: int) -> np.ndarray:
    """HF eager reference: FP32 softmax, cast P to BF16, BF16xBF16 A@V, FP32 accumulate."""
    scale = 1.0 / np.sqrt(D)
    s_pad = num_tiles * BN
    out = np.zeros((n_q, s_pad, D), np.float64)
    for h in range(n_q):
        q = q_heads[int(q_local[h]), :valid_len].astype(np.float64)
        k = k_group[:valid_len].astype(np.float64)
        v = v_group[:valid_len].astype(np.float64)
        score = q @ k.T * scale
        allowed = np.arange(valid_len)[None, :] <= np.arange(valid_len)[:, None]
        score = np.where(allowed, score, -np.inf)
        top = score.max(axis=1, keepdims=True)
        p = np.exp(score - top)
        p /= p.sum(axis=1, keepdims=True)
        pv = bf16_roundtrip(p).astype(np.float64)
        out[h, :valid_len] = pv @ v
    return out


def decode_o_plane(o_plane: np.ndarray, num_wg: int) -> np.ndarray:
    """Raw uint32 O plane -> [num_wg][64][128] bf16-valued fp32 (low half = even d)."""
    words = np.ascontiguousarray(o_plane, dtype=np.uint32).reshape(num_wg, BM, D // 2)
    lo = (words & np.uint32(0xFFFF)).astype(np.uint32) << 16
    hi = (words >> 16).astype(np.uint32) << 16
    f = np.empty((num_wg, BM, D), np.uint32)
    f[..., 0::2] = lo
    f[..., 1::2] = hi
    return f.view(np.float32)


def unpack_o(o_plane: np.ndarray, q_local, n_q: int, num_wg: int, valid_len: int) -> np.ndarray:
    """Packed O plane [num_wg][64 rows][128] -> [n_q][num_wg*8][128] bf16-valued fp32."""
    tokens = num_wg * TOKENS_PER_WG
    out = np.zeros((n_q, tokens, D), np.float32)
    of = decode_o_plane(o_plane, num_wg)
    for wg in range(num_wg):
        for h in range(n_q):
            for t in range(TOKENS_PER_WG):
                i = wg * TOKENS_PER_WG + t
                if i >= valid_len:
                    continue
                raw = of[wg, h * TOKENS_PER_WG + t]
                out[h, i] = raw
    return out


def reference_rows_online(q_heads, k_group, v_group, q_local, n_q, tokens,
                          valid_len: int, use_bf16_p: bool = True) -> np.ndarray:
    """Online-BF16 reference for a subset of query rows (max-scale smoke tests)."""
    scale = np.log2(np.e) / np.sqrt(D)
    out = np.zeros((n_q, len(tokens), D), np.float64)
    for h in range(n_q):
        qh = q_heads[int(q_local[h])].astype(np.float64)
        kk = k_group[:valid_len].astype(np.float64)
        vv = v_group[:valid_len].astype(np.float64)
        for tj, i in enumerate(tokens):
            if i < 0 or i >= valid_len:
                continue
            m = -1e30
            l = 0.0
            numer = np.zeros(D, np.float64)
            for t in range(i // BN + 1):
                lo = t * BN
                hi = min((t + 1) * BN, valid_len, i + 1)
                if lo >= hi:
                    break
                st = qh[i] @ kk[lo:hi].T * scale
                local = st.max()
                new = max(m, local)
                alpha = np.exp2(m - new)
                p = np.exp2(st - new)
                pv = bf16_roundtrip(p).astype(np.float64) if use_bf16_p else p
                numer = numer * alpha + pv @ vv[lo:hi]
                l = l * alpha + p.sum()
                m = new
            out[h, tj] = numer / max(l, 1e-300)
    return out
