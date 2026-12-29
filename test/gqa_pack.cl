// GQA packing kernels for the head-major SPEC_gqa_attention.md contract.
//
// The attention kernel in xe_hpg/out_gqa is the production H3 device code. It
// consumes the same Q-panel, K-tile and V-tile formats as the H3 attention; only
// the 64-row block order changes to row = head_slot*8 + token. These kernels turn
// the head-major raw tensors into those planes, and the packed O back into the
// head-major output. They are compiled at load time by gqa_attn.cpp (v1), so the
// release build keeps its existing host-only dependency set.

// Q panel: [k16 8][query-block 8][64 dwords], 16 KiB per workgroup. For GQA the
// query-block index is the Q-head slot and the 8 rows of a block are 8 tokens.
// q: [Qc][S_pad][128] bf16, q_local: n_q local Q head indices.
__kernel void gqa_pack_q(__global const ushort *q, int S_pad,
                         __global const int *q_local, int n_q, int valid_len,
                         __global uint *dst) {
    unsigned i = get_global_id(0);
    unsigned wg = i >> 12;
    unsigned r = i & 4095u;
    unsigned kbq = r >> 6;
    unsigned kb = kbq >> 3;
    unsigned qb = kbq & 7u;
    unsigned jj = (r >> 4) & 3u;
    unsigned a = (r >> 1) & 7u;
    unsigned b = r & 1u;
    unsigned phase = (0xE4u >> (2u * (qb & 3u))) & 3u;
    unsigned j = jj ^ phase;
    unsigned dp = 2u * j + b;
    unsigned d = kb * 16u + 2u * dp;
    unsigned token = wg * 8u + a;
    unsigned word = 0u;
    if ((int)qb < n_q && (int)token < valid_len) {
        unsigned head = (unsigned)q_local[qb];
        const __global ushort *p =
            q + ((size_t)head * (size_t)S_pad + (size_t)token) * 128u + d;
        word = (unsigned)p[0] | ((unsigned)p[1] << 16);
    }
    dst[i] = word;
}

// K tile: [tile][partition 2][k16 8][2][2][32 dwords], same permutation as
// packer.py k_tiles. k: [S_pad][128] bf16 for the group's KV head.
__kernel void gqa_pack_k(__global const ushort *k, int row_stride,
                         __global uint *dst, unsigned ndwords) {
    unsigned i = get_global_id(0);
    if (i >= ndwords) return;
    unsigned lt = i >> 11;
    unsigned idx = i & 2047u;
    unsigned T1 = idx >> 10;
    unsigned T2 = (idx >> 7) & 7u;
    unsigned T4 = (idx >> 6) & 1u;
    unsigned T3 = (idx >> 5) & 1u;
    unsigned mg = idx & 31u;
    unsigned T5 = mg >> 3;
    unsigned T6 = mg & 7u;
    unsigned key = T1 * 16u + T3 * 8u + T4 * 4u + T5;
    unsigned d = T2 * 16u + T6 * 2u;
    const __global ushort *p =
        k + (size_t)(lt * 32u + key) * (size_t)row_stride + d;
    dst[i] = (unsigned)p[0] | ((unsigned)p[1] << 16);
}

// V tile: [tile][partition 4][k16 2][4][2][4][16], same permutation as
// packer.py v_tiles. Pairs adjacent keys of the same d.
__kernel void gqa_pack_v(__global const ushort *v, int row_stride,
                         __global uint *dst, unsigned ndwords) {
    unsigned i = get_global_id(0);
    if (i >= ndwords) return;
    unsigned lt = i >> 11;
    unsigned idx = i & 2047u;
    unsigned d32 = idx >> 9;
    unsigned k16 = (idx >> 8) & 1u;
    unsigned n3 = (idx >> 7) & 1u;
    unsigned n5 = (idx >> 6) & 1u;
    unsigned n4 = (idx >> 5) & 1u;
    unsigned n6 = idx & 31u;
    unsigned d = d32 * 32u + n3 * 16u + n4 * 8u + n5 * 4u + (n6 >> 3);
    unsigned key = k16 * 16u + (n6 & 7u) * 2u;
    const __global ushort *p =
        v + (size_t)(lt * 32u + key) * (size_t)row_stride + d;
    dst[i] = (unsigned)p[0] | ((unsigned)p[row_stride] << 16);
}

// Packed O -> head-major O. One work item is one dword of one (head, token) row
// of the group's q_local heads. Padded tokens are written as zero, so a group
// call never leaks its private row-plane garbage into the contract output.
__kernel void gqa_unpack_o(__global const uint *src, __global ushort *o,
                           int S_pad, __global const int *q_local, int n_q,
                           int valid_len) {
    unsigned i = get_global_id(0);
    unsigned dwords_per_row = 64u;
    unsigned token = i / (unsigned)(n_q * dwords_per_row);
    unsigned rem = i - token * (unsigned)(n_q * dwords_per_row);
    unsigned h = rem / dwords_per_row;
    unsigned dword = rem & (dwords_per_row - 1u);
    if ((int)h >= n_q) return;
    unsigned head = (unsigned)q_local[h];
    __global ushort *d =
        o + ((size_t)head * (size_t)S_pad + (size_t)token) * 128u + 2u * dword;
    if ((int)token >= valid_len) {
        d[0] = 0;
        d[1] = 0;
        return;
    }
    unsigned wg = token >> 3;
    unsigned t = token & 7u;
    unsigned row = h * 8u + t;
    unsigned word = src[wg * 4096u + row * 64u + dword];
    d[0] = (ushort)(word & 0xFFFFu);
    d[1] = (ushort)(word >> 16);
}
