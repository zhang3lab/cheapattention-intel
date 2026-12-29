# `xe_hpg/` — Xe-HPG device code

This directory is the Xe-HPG-specific part of the release: the nGEN generator and the
native binaries it emits. The host launcher, layout packer, ABI documentation and
verification tools stay at the release root and are shared with any future architecture
directory.

## Target

- Architecture: Intel Xe-HPG (`ngen::HW::XeHPG`), tested on Intel Arc A750.
- Execution shape: 128 threads / 16 SGs per workgroup, 256 GRF, 28,672 B SLM,
  SIMD8 DPAS, one entry point named `joint`.
- Data type and shape: bf16 inputs/output, head dimension **128** by default and **64**
  in the padded-D128 D64 mode; 64 queries per workgroup, 32 keys per tile. The GQA mode
  keeps the same tile shape but interprets the 64 query rows as **8 tokens x 8 Q-head
  slots** (row = head_slot*8 + token), so a K/V tile is shared by up to 8 Q heads.
- Grid: one workgroup owns a 64-query block; one dispatch covers `blocks` workgroups.
  GQA uses `ceil(valid_len/8)` workgroups, one dispatch per local KV group.

The production configuration is fixed in `gen_prod.cpp`: per-workgroup wide Q copy, fused
K/V addressing, no dummy DPASWs, O recalibration in 4-tile batches (`dose4`), direct bf16
O write, separate O (`state`) and m/l checkpoints, and split-attention `den` export. The
D64 switch reuses that kernel and skips the zero-padded upper half; it does not change
the D128 ABI or plane formats.

## Build

```sh
./build.sh
```

builds `gen_prod.cpp` against the vendored nGEN at `../third_party/ngen` (oneDNN
v3.15-rc) and runs it twice, producing `out/prod_*.bin` / `out/SHA256SUMS` (D=128) and
`out_d64/prod_*.bin` / `out_d64/SHA256SUMS` (padded-D128 D=64). Builds are reproducible:
the current binaries hash-match the pre-rebase production sets, so the nGEN migration
did not change a single emitted instruction.

`gen_prod` takes an optional output directory and `--d64` or `--gqa`, for example
`./gen_prod out_d64 --d64` / `./gen_prod out_gqa --gqa`. It emits exactly the production
bf16 configuration selected by the flag. GQA adds a causal mask on the last key tile
and derives the workgroup's tile count from `groupID`; `phasecode` carries `valid_len`
and `iters` is ignored (see `../GQA.md`). The int8 QK experiments are intentionally not
present; the 64-thread and shared-Q-panel variants are not part of this release either.

## Binaries

| binary | role |
|---|---|
| `out/prod_whole_def.bin` | one dispatch over all tiles; no checkpoint, no `den` write |
| `out/prod_first_uc.bin` | first segment of a split chain; initialises `state` / `ml`, writes `den` |
| `out/prod_middle_uc.bin` | middle segment; restores and updates `state` / `ml`, writes `den` |
| `out/prod_last_uc.bin` | final segment; restores `state` / `ml`, normalises and writes bf16 `o` |
| `out/prod_first_def.bin` | default-cache sibling of `first_uc` (A/B use) |
| `out/prod_middle_def.bin` | default-cache sibling of `middle_uc` (A/B use) |
| `out/prod_last_def.bin` | default-cache sibling of `last_uc` (A/B use) |

`out_d64/` contains the same seven filenames emitted with `--d64`, with the same roles.
`out_gqa/` contains the GQA kernel (`gqa_whole_def.bin`), which is the production H3
device code with the 8-token x 8-head row order and the causal tile mask.
The `_uc` variants use `L1UC_L3UC` for the checkpoint traffic; `_def` uses the nGEN
default cache settings. The production split chain uses `prod_whole_def.bin` for a
single dispatch and `prod_first_uc.bin` / `prod_middle_uc.bin` / `prod_last_uc.bin` for
the segmented path. The cache siblings are not different kernel shapes.

The D64 bins keep the D128 plane formats, strides and score scale: they are the
padded-D128 D64 mode described in [`../README.md`](../README.md#d64-mode-padded-d128).
A native D=64 layout/scale is tracked in [`../TODO.md`](../TODO.md).

The nine argument slots and their sizes are documented in [`../README.md`](../README.md#kernel-abi).
The retired `phasecode` argument is still present and ignored. Segments are addressed
with `iters = n | (first_absolute_tile << 16)`; both fields are 16 bits.

## Verification notes

The current binaries were validated on an Arc A750 with the release launcher:

- `tools/verify_real.py --mode int` and `--mode normal`: 0 values outside the bf16 band
  at seq 32,768 (max abs 8.48e-3 / 1.34e-4).
- `tools/den_check.py`: `den` max relative error 8.5e-7; `state/max(1,den)` reproduces
  the `whole` bf16 output to at most 1 ULP.
- `tools/whole_split_check.py --seq 65536 --segments 4 --heads 56`: **0 of 469,762,048**
  bf16 values differ between `whole` and the segmented chain.
- `tools/whole_split_check.py --seq 61056 --segments 4`: 0 of 7,815,168 values differ
  with the non-power-of-two segment length `n = 477`.
- Production shape (512 workgroups × 1024 tiles, four 256-tile segments): 8.45 ms per
  head, 65.0 TF/s, 118.4 ms per layer at 14 heads.

D64 (`out_d64`) gates on the same A750:

- `tools/verify_real.py --d64 --mode int` and `--mode normal`: 0 values outside the bf16
  band; D64 is bitwise identical to D128 on the zero-padded planes.
- `tools/den_check.py --d64 --seq 2048`: passed; `den` max relative error 4.9e-7,
  `state/max(1,den)` vs `whole` max 0 ULP.
- `tools/whole_split_check.py --d64 --seq 61056 --segments 4`: 0 of 7,815,168 values
  differ.

GQA (`out_gqa`, `../GQA.md`):

- `python3 test/verify_gqa.py`: P=2..8 maps, T2VA 26-token padding for every P,
  partial groups (P=3/5/6/7), `valid_len = S_pad`, causality and fail-fast checks pass.
- `python3 test/verify_gqa.py --large`: Ref2VA 4113 tokens (S_pad 4352) passes; max
  abs vs the online BF16-probability reference 0.00782, vs FP32 0.0111, vs HF 0.0166.
- `python3 test/bench_gqa.py`: one group (n_q=8, one A750), median kernel time
  ~0.7–1.0 ms at 4113 tokens and ~17.2 ms at 24000 tokens (packing excluded).
- No split-K/checkpoint path in v1; the production H3 `whole/first/middle/last`
  binaries and the D64 mode are unchanged.

The segmented path is bit-identical only when segments are serialised (the OpenCL
reference launcher uses an in-order queue). A Level Zero driver must insert a barrier
between segments and between heads that reuse a checkpoint slot; see the queue-ordering
note in the root README.
