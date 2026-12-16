# `xe_hpg/` — Xe-HPG device code

This directory is the Xe-HPG-specific part of the release: the nGEN generator and the
native binaries it emits. The host launcher, layout packer, ABI documentation and
verification tools stay at the release root and are shared with any future architecture
directory.

## Target

- Architecture: Intel Xe-HPG (`ngen::HW::XeHPG`), tested on Intel Arc A750.
- Execution shape: 128 threads / 16 SGs per workgroup, 256 GRF, 28,672 B SLM,
  SIMD8 DPAS, one entry point named `joint`.
- Data type and shape: bf16 inputs/output, head dimension **128**, 64 queries per
  workgroup, 32 keys per tile.
- Grid: one workgroup owns a 64-query block; one dispatch covers `blocks` workgroups.

The production configuration is fixed in `gen_prod.cpp`: per-workgroup wide Q copy, fused
K/V addressing, no dummy DPASWs, O recalibration in 4-tile batches (`dose4`), direct bf16
O write, separate O (`state`) and m/l checkpoints, and split-attention `den` export.

## Build

```sh
./build.sh
```

builds `gen_prod.cpp` against the vendored nGEN at `../third_party/ngen` (oneDNN
v3.15-rc) and runs it, producing `out/prod_*.bin` and `out/SHA256SUMS`. Builds are
reproducible: the current binaries hash-match the pre-rebase production set, so the nGEN
migration did not change a single emitted instruction.

`gen_prod` takes an optional output directory (`./gen_prod out` by default). It emits
exactly the production bf16 D=128 configuration. The D64/VAE code path and the int8 QK
experiments are intentionally not present; the 64-thread and shared-Q-panel variants are
not part of this release either.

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

The `_uc` variants use `L1UC_L3UC` for the checkpoint traffic; `_def` uses the nGEN
default cache settings. The production split chain uses `prod_whole_def.bin` for a
single dispatch and `prod_first_uc.bin` / `prod_middle_uc.bin` / `prod_last_uc.bin` for
the segmented path. Both cache variants are bf16 D=128; they are not different kernel
shapes.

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

The segmented path is bit-identical only when segments are serialised (the OpenCL
reference launcher uses an in-order queue). A Level Zero driver must insert a barrier
between segments and between heads that reuse a checkpoint slot; see the queue-ordering
note in the root README.
