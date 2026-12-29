# CheapAttention — Intel Xe-HPG release

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

A native Intel Xe-HPG attention kernel for **bf16**. The release ships head dimension
128 and, separately, a 64-wide mode that is zero-padded into the D128 planes. One dispatch
is a block of 64 queries against a sequence of 32-key tiles; the kernel is built for the
production shape of **128 threads / 16 SGs**, with a split-attention ABI that supports
`whole` and segmented (`first` / `middle` / `last`) dispatches.

**Scope of this release**

- bf16 inputs and bf16 output, `D = 128`.
- D=64 mode: 64-wide heads zero-padded into the existing D128 planes (bit-compatible
  with D128 on the same padded planes). A true native D=64 layout and scale is tracked in
  [`TODO.md`](TODO.md).
- Xe-HPG device code and binaries (tested on Intel Arc A750).
- Production split scheme and the 9-argument ABI.
- No int8 QK experiments.
- The 64-thread shape, the shared-panel microbenchmark shape and the research fixtures
  are not part of this release.

The vendored nGEN is **oneDNN v3.15-rc**. The release generator is built against it; the
emitted kernels are byte-for-byte identical to the pre-rebase production binaries, so the
nGEN migration changes neither ABI nor codegen output.

## Layout

```text
release/
├── README.md              this file (architecture-neutral contract and usage)
├── TODO.md                release roadmap (true native D=64 attention)
├── build.sh               builds host launchers/test tools, then the architecture
├── launcher.cpp           OpenCL reference launcher / benchmark harness
├── packer.py              [head][d][seq] -> Q/K/V planes and fp64 reference
├── GQA.md                 GQA attention core (Qwen3-VL text, v1)
├── tools/
│   ├── verify_real.py     end-to-end bf16 O vs fp64 reference
│   ├── den_check.py       split-attention `den` ABI check
│   └── whole_split_check.py  `whole` vs segmented bitwise gate
├── test/
│   ├── gqa_attn.h/.cpp    GQA card map + synchronous OpenCL operator
│   ├── gqa_pack.cl        head-major Q/K/V/O <-> kernel planes (GQA)
│   ├── gqa_ref.py         GQA references and layout packers
│   ├── gqa_launcher.cpp   packed-plane GQA kernel bring-up/timing
│   ├── gqa_operator_test.cpp  map/operator test driver
│   ├── verify_gqa.py      GQA map/operator/causality/fail-fast checks
│   └── bench_gqa.py       GQA kernel-only timing
├── third_party/
│   ├── README.md          nGEN provenance
│   └── ngen/              nGEN from oneDNN v3.15-rc (MIT)
└── xe_hpg/                Xe-HPG-specific generator and device binaries
    ├── README.md
    ├── gen_prod.cpp       nGEN generator (bf16 D=128 and padded D=64)
    ├── build.sh           generator -> xe_hpg/out and xe_hpg/out_d64
    ├── gen_prod           built generator (x86-64 host tool)
    ├── out/               seven D=128 kernels + SHA256SUMS
    └── out_d64/           seven padded-D128 D=64 kernels + SHA256SUMS
```

The host-side components are architecture-neutral: `launcher.cpp`, `packer.py` and the
tools know the 9-argument ABI, not the target ISA. Device code, device binaries and the
generator are architecture-specific and live under `xe_hpg/`. A future Xe generation can
be added as a sibling directory (for example `xe2/`) with its own generator and `out/`;
the shared launcher selects the directory with `--bins`. `./build.sh <arch>` builds a
named architecture (default `xe_hpg`).

## Build

Requirements: a C++17 compiler, OpenCL headers and an Intel OpenCL/Level Zero runtime;
Python 3 with NumPy for the verification tools. nGEN is vendored, so the build needs no
network or SYCL toolchain.

```sh
./build.sh                 # launcher + all Xe-HPG kernels
./build.sh xe_hpg          # same, explicit architecture
./xe_hpg/build.sh          # kernels only
```

`build.sh` compiles `launcher.cpp` into `./launcher`, then invokes `<arch>/build.sh`,
which compiles `gen_prod.cpp` against `third_party/ngen` and writes
`xe_hpg/out/prod_*.bin` plus a `SHA256SUMS` manifest. `CXX` and `NGEN` may be overridden
if needed. The built `launcher` and `xe_hpg/gen_prod` are included for convenience and
are rebuilt by these scripts.

The Xe-HPG build emits both sets:

```sh
./gen_prod out                  # D=128
./gen_prod out_d64 --d64        # D=64, padded into the D128 planes
```

The launcher defaults to `--bins xe_hpg/out` when run from the release root. Select the
D=64 set with `--bins xe_hpg/out_d64`.

## Kernel ABI

One dispatch runs `blocks` workgroups of 128 threads. In the canonical shape
`blocks = seq / 64`, `tiles = seq / 32`; one workgroup owns 64 queries. There are nine
kernel arguments:

| # | name | type / size | meaning |
|---|---|---|---|
| 0 | `q` | bf16, 16 KiB per workgroup | this workgroup's Q block, panel formatted |
| 1 | `k` | bf16, `tiles × 8 KiB` | K plane for one head |
| 2 | `v` | bf16, `tiles × 8 KiB` | V plane for one head |
| 3 | `o` | bf16, 16 KiB per workgroup | output plane, `[token][d]`, `token = wg*64 + q` |
| 4 | `state` | fp32, 32 KiB per workgroup | raw fp32 O numerator checkpoint; one slot per in-flight head |
| 5 | `ml` | fp32, 64 B per SG | `[max, half-row denominator]` per lane; one slot per in-flight head |
| 6 | `den` | fp32, 64 values per workgroup | raw per-token softmax denominator |
| 7 | `iters` | u32 | `n \| (first_absolute_tile << 16)`; `n` = tiles in this segment |
| 8 | `phasecode` | u32 | retired; ignored, pass 0 |

Notes:

- Sizes per workgroup are for 64 tokens. For `blocks` workgroups: `state` is
  `blocks × 32 KiB` (16 MiB at 512 blocks), `ml` is `blocks × 1 KiB` (512 KiB), and
  `den` is `blocks × 256 B` (128 KiB) per head slot.
- `state` and `ml` must persist between the segments of one head and must not be reused
  by another in-flight head. A runtime that serialises heads may reuse one allocation.
  `den` is per head and is written by `first` / `middle`.
- `n` and `first_absolute_tile` are 16-bit fields. A segment length and the first tile of
  its last segment must both fit in 16 bits.
- `whole` does not read or write the checkpoint buffers; it ignores the high half of
  `iters`. `first` initialises the checkpoint, `middle` restores and updates it, `last`
  restores it and writes the normalised bf16 `o`.
- The retired `phasecode` slot stays so existing callers keep their argument list. Tile
  wrapping is now an explicit `tile mod n`; it is not limited to power-of-two segment
  lengths and has no 1024-tile mask.

The generated kernel binary exports one entry point, `joint`.

## D64 mode (padded D128)

The `xe_hpg/out_d64` binaries are emitted by `gen_prod out_d64 --d64`. This is the
**padded-D128** D64 mode: a 64-wide head is zero-padded into the existing D128 planes.
The 9-argument ABI, plane formats, SG role map, register/SLM plans and
`state` / `ml` / `den` strides are unchanged. The kernel only skips the all-zero upper
half:

- QK runs the first four of the eight k16 blocks (d 0..63);
- the per-workgroup Q copy moves only the low 8 KiB of the 16 KiB panel;
- SGs 8..15 (O d-chunks 64..127) skip the PV body and the upper V loads.

The input adapter is `packer.pad_d64_to_d128()`; the launcher is the same. On
zero-padded planes the D64 output is bit-identical to the D128 output (including the
zero upper half) — `tools/verify_real.py --d64` checks both the fp64 reference and this
bitwise equivalence.

This mode keeps the D128 score scale `log2(e)/sqrt(128)`. It is therefore numerically
the zero-padded D128 attention, **not** a true 64-dimensional attention with
`1/sqrt(64)` scaling; a native D64 layout/scale is tracked in [`TODO.md`](TODO.md).

## Input layout

`packer.py` converts the Ulysses all-to-all layout `[head][d][seq]` (bf16) into the
three planes. The kernel's planes are:

| plane | format |
|---|---|
| Q block | `[k16 8][query-block 8][64 dwords]`, 16 KiB per 64-query block; owner phase `(0xE4 >> 2*(qb%4)) & 3` |
| K tile | `[part 2][k16 8][2][2][32 dwords]` (`pack(K,2)`, last two axes swapped), 8 KiB |
| V tile | `[part 4][k16 2][4][2][4][16]` (`pack(V,4)`, axes 4/5 swapped), 8 KiB |

`packer.from_raw(k_raw, v_raw, q_raw)` takes one `[head][d][seq]` tensor per operand and
returns the flattened `uint32` Q/K/V planes. The head is the outermost axis; each head's
K and V planes are contiguous (`tiles × 8 KiB`) and its Q plane is contiguous
(`blocks × 16 KiB`).

## Split-attention protocol

For a head split into key segments:

- **whole**: one dispatch over all tiles, bf16 `o` written directly. No checkpoint.
- **chain**: dispatch `first`, zero or more `middle`, then `last`. Each dispatch receives
  `iters = segment_tiles | (first_absolute_tile << 16)`. `state` and `ml` carry the raw
  fp32 numerator between segments; `last` normalises with the denominator it recomputes.
- **split partials**: every segment can be dispatched as `first`, each into its own
  `state` / `ml` / `den` slot. `den` is the raw per-token denominator (not `1/den`, and
  not clamped), so the host reduce is

  ```text
  O[token][d] = sum_j alpha_j * numer_j[token][d] / sum_j alpha_j * den_j[token]
  alpha_j = exp2(m_j - M)
  ```

`den` is written by `first` and `middle` and ignored by `whole` and `last`. The fp32
`state` is the kernel's internal per-SG numerator layout; `tools/den_check.py` contains
the reference decoder (`decode_state`) and the exact `den` index mapping. `ml` stores
`[max, half-row denominator]` per lane; the two rows of a token are summed into `den`.

**Queue ordering:** the reference launcher uses an OpenCL in-order queue, which serialises
the segments and makes the checkpoint chain deterministic. If the same kernels are
driven from a Level Zero command list, add a barrier between segments (and between heads
that reuse a `state` / `ml` slot) — a later segment may otherwise read a checkpoint that
has not landed yet. The kernels do not synchronise across dispatches.

## GQA attention (Qwen3-VL text, v1)

The release also implements the GQA attention core defined in
`cheapfusers/rt/SPEC_gqa_attention.md`: 64 Q heads / 8 KV groups, head_dim 128,
causal, BF16 in/out, FP32 softmax, one dispatch per local KV group, and
`GqaCardMap` P=2..8 head/group assignment. The device kernel is
`xe_hpg/out_gqa/gqa_whole_def.bin`; it keeps the H3 9-argument ABI but uses
`phasecode` as `valid_len` and ignores `iters` (the workgroup's tile count is
derived from `groupID`). The 64 query rows are 8 tokens x 8 Q-head slots, so a
K/V tile is loaded once and reused by up to eight Q heads. See
[`GQA.md`](GQA.md) for the ABI, map, host API, packing, verification results and
measured performance. The Level Zero runtime wrapper for this kernel lives in
`cheapfusers/rt` (`src/gqa_attn.*`, `kernels/gqa_pack.cl`, `test/gqa_attn_test.cpp`;
see `rt/GQA_ATTN.md`).

```sh
./test/gqa_operator_test --map-test
python3 test/verify_gqa.py
python3 test/verify_gqa.py --large     # Ref2VA 4113-token work point
python3 test/bench_gqa.py --valid-len 24000
```

## Verification

Run from the release root after `./build.sh`:

```sh
python3 tools/verify_real.py --mode int        # D=128, fp64 reference, spiky inputs
python3 tools/verify_real.py --mode normal     # D=128, fp64 reference, N(0,1)
python3 tools/den_check.py --seq 2048          # D=128 den export / combine(1) gate
python3 tools/whole_split_check.py --seq 61056 --segments 4   # n = 477, not 2^k
python3 tools/whole_split_check.py --seq 65536 --segments 4 --heads 56

python3 tools/verify_real.py --d64 --mode int      # D=64 padded D128, + D128 equivalence
python3 tools/verify_real.py --d64 --mode normal
python3 tools/den_check.py --d64 --seq 2048
python3 tools/whole_split_check.py --d64 --seq 61056 --segments 4
```

Measured on Intel Arc A750 with the binaries in `xe_hpg/out`:

| gate | result |
|---|---|
| `verify_real.py --mode int` (seq 32768, 4 segments) | 0 values outside the bf16 band; max abs 8.48e-3 |
| `verify_real.py --mode normal` | 0 values outside the band; max abs 1.34e-4 |
| `den_check.py --seq 2048` | passed; `den` max rel 8.5e-7; `state/max(1,den)` vs bf16 `whole` max 1 ULP |
| `whole_split_check.py --seq 61056 --segments 4` | 0 of 7,815,168 values differ (n = 477) |
| `whole_split_check.py --seq 65536 --segments 4 --heads 56` | 0 of 469,762,048 values differ |
| production shape (512 WG × 1024 tiles, 4 × 256-tile segments) | 8.45 ms / head, 65.0 TF/s, 118.4 ms / layer (14 heads) |

D64 (padded-D128 mode, `xe_hpg/out_d64`):

| gate | result |
|---|---|
| `verify_real.py --d64 --mode int` | 0 values outside the band; D64 vs D128 bitwise equal on all 4,194,304 values |
| `verify_real.py --d64 --mode normal` | 0 values outside the band; max abs 7.85e-5; D64 vs D128 bitwise equal |
| `den_check.py --d64 --seq 2048` | passed; `den` max rel 4.9e-7; `state/max(1,den)` vs `whole` max 0 ULP |
| `whole_split_check.py --d64 --seq 61056 --segments 4` | 0 of 7,815,168 values differ |

The `whole` and segmented paths are bit-identical when the segments are serialised as
above; that is the intended checkpoint-chain invariant.

## Files

| file | role |
|---|---|
| `launcher.cpp` | compile-type OpenCL launcher: per-head planes, 4 segments, timing, `--single` / `--den-out` ABI hooks, host-cost mode |
| `packer.py` | input packers, fp64 reference |
| `tools/verify_real.py` | end-to-end acceptance against the fp64 reference |
| `tools/den_check.py` | `den` ABI check and `state/den == whole` gate |
| `tools/whole_split_check.py` | `whole` vs segmented bitwise gate |
| `GQA.md` | GQA operator contract, ABI, map, verification and measurements |
| `test/gqa_attn.h/.cpp` | `GqaCardMap`/`GqaGroupDesc` + synchronous OpenCL operator |
| `test/gqa_pack.cl` | head-major Q/K/V/O packing kernels (compiled at load in v1) |
| `test/gqa_ref.py` | GQA reference math and layout packers |
| `test/verify_gqa.py` | GQA map/operator/causality/fail-fast acceptance |
| `test/bench_gqa.py` | GQA kernel-only timing |
| `xe_hpg/gen_prod.cpp` | Xe-HPG bf16 generator (D=128, padded D=64 and GQA) |
| `xe_hpg/out/` | seven D=128 production kernels and `SHA256SUMS` |
| `xe_hpg/out_d64/` | seven padded-D128 D=64 kernels and `SHA256SUMS` |
| `TODO.md` | roadmap: true native D=64 attention |
| `xe_hpg/README.md` | Xe-HPG generator, binary sets and measured notes |

## Third-party

nGEN is vendored from oneDNN v3.15-rc under its MIT license; see
[`third_party/README.md`](third_party/README.md) and
[`third_party/ngen/COPYRIGHT`](third_party/ngen/COPYRIGHT).
