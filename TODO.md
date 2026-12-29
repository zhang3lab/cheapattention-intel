# TODO

## [ ] True D=64 attention (native layout, native scale)

**Status:** not implemented. Tracked 2026-12-20.

### Current state

The D64 binaries in `xe_hpg/out_d64` are a **padded-D128** mode: a 64-wide head is
zero-padded into the existing D128 planes. The kernel keeps the D128 plane formats,
tile/panel layouts, SG role map, register/SLM plans, 9-argument ABI and
`state` / `ml` / `den` strides; it only skips the zero upper half (four of eight k16 QK
steps, half the Q copy, and the upper two O d-chunk PV bodies). Its score scale is still
`log2(e) / sqrt(128)`.

Consequences:

- On the same zero-padded planes the D64 output is bit-identical to D128. This is a
  correctness property of the current mode, not a native D64 attention.
- Because the scale is `1/sqrt(128)`, the softmax temperature is not the standard
  `1/sqrt(64)` of a true 64-dimensional head.
- The planes, tiles and checkpoints are still D128-sized (K/V 8 KiB per tile, Q/O 16 KiB
  per workgroup), so there is no native memory or packing saving.

### Goal

Implement a native `head_dim = 64` Xe-HPG kernel (below `xe_hpg/`) that:

- uses compact D=64 planes and native tile/panel layouts (no zero-padded upper half),
- computes the attention score with `scoreScale = log2(e) / sqrt(64)` (or an equivalent
  host-side Q pre-scale), and
- has its own packer, reference, checkpoint/denominator mapping and tests.

### Work items

- [ ] **Generator.** Add a native D64 codegen path (keep the existing padded mode
      available under a distinct name/directory for compatibility). Recompute the SG
      token/d mapping, QK/PV schedule, SLM plan and register plan for 64 dims.
- [ ] **Layouts.** Q block 64 queries × 64 d = 8 KiB; K/V tile 32 keys × 64 d = 4 KiB;
      O block 8 KiB. Redefine the tile/panel swizzles and the `state` / `ml` / `den`
      strides and checkpoint sizes.
- [ ] **Packer.** Add a native D64 input packer (raw `[head][64][seq]` -> compact D64
      planes) and an independent fp64 reference. Keep the existing D128 packer and the
      `pad_d64_to_d128` adapter for the current padded mode.
- [ ] **ABI / runtime.** Decide whether the native kernel keeps the 9-argument ABI with
      smaller strides or introduces a versioned D64 ABI. Update launcher geometry,
      `ml` / `den` decode helpers, and split/partial combine if the mapping changes.
- [ ] **Verification.** Add a D64 native acceptance gate against an fp64 D=64 reference,
      a `whole` vs segmented bitwise gate, and a test that D128 binaries are unchanged.
- [ ] **Docs.** Document the native D64 footprint, ABI, scale and performance separately
      from the current padded-D128 D64 mode.

### Acceptance

- [ ] No zero-padded upper half is allocated, read or written by the native D64 path.
- [ ] Native D64 matches an independent fp64 D=64 reference within the bf16 acceptance
      band, with the `1/sqrt(64)` score scale.
- [ ] Native D64 `whole` and the segmented chain are bit-identical when serialised.
- [ ] The D128 binaries and D128 outputs are unchanged (hash/bitwise regression).
- [ ] The existing padded-D128 D64 mode remains selectable for A/B compatibility.
- [ ] Measured performance is recorded; do not assume a 2x speedup (the current VAE
      work point is latency/K-load bound rather than DPAS bound).

### Notes

- Changing to the true `1/sqrt(64)` scale changes numerics relative to the current
  padded-D128 D64 mode (the latter was used as a bit-compatible drop-in for D128).
  Treat native D64 as an opt-in path until the VAE / model acceptance data agrees.
- The historical design audit is outside this release tree; its main conclusions are
  captured above. The native layout affects generator, packer, launcher and checkpoint
  decoding together, so land them as one ABI change.


## [ ] GQA v1 follow-ups (Qwen3-VL text, 2026-12-25)

The v1 GQA attention core is implemented in this tree (see [`GQA.md`](GQA.md));
the remaining work is runtime integration and hardening:

- [ ] Add a split-K/checkpoint path if a work point needs it (v1 is one
      `gqa_whole_def` dispatch per local KV group; the H3 split ABI is untouched).
- [ ] Implement the optional `strict_hf` mode (round QK scores to BF16 before
      softmax) and record its tolerance against the default FP32-score path.
- [ ] Move the head-major packing kernels from load-time OpenCL source (`test/gqa_pack.cl`)
      to AOT binaries and add the Level Zero/USM integration in `cheapfusers/rt`
      (the `GqaGroupDesc`/`GqaCardMap` contract and the kernel ABI are portable).
- [ ] Hardware-validate P=5/6/7/8 across real cards; current operator tests run the
      per-group paths on one A750. P=2/4 are the only multi-card-ready mappings on
      the current four-card machine.
- [ ] Extend the 24k-token check from sampled rows (current) to a full-row
      reference; 4113 is currently the largest full comparison.
- [ ] Confirm the runtime's `S_pad % (P*64)` and per-card `Gc` checks match the
      host map builder and A2A replication rules.
