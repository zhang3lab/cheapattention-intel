// gqa_attn.h -- Qwen3-VL text GQA attention operator (v1) for the release tree.
//
// The device kernel is `xe_hpg/out_gqa/gqa_whole_def.bin` (gen_prod.cpp --gqa):
// one dispatch per local KV group, 8 query tokens x 8 Q-head slots per workgroup,
// key tiles [0, groupID/4] with the last tile causally masked, FP32 online softmax
// and BF16 RNE output. The device ABI is the H3 9-argument ABI with two GQA
// changes: `iters` is ignored (tile count comes from groupID), and `phasecode`
// carries valid_len.
//
// This header also defines the host-side head/group map from SPEC_gqa_attention.md
// §3/§4 and a synchronous OpenCL operator. `run_device` consumes cl_mem handles
// (the release-tree analogue of the runtime's device pointers); `run_host` is a
// convenience wrapper for bring-up and tests. The pads/planes themselves are
// produced on the device by gqa_pack.cl (compiled at load time in v1).
#pragma once

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#include <string>

struct GqaCardMap {
    int P = 0, card = 0;
    int q_start = 0, Qc = 0;
    int Gc = 0;
    int kv_global[8] = {};
    int q_kv_local[64] = {};
    int group_nq[8] = {};
    int group_q_local[8][8] = {};
};

struct GqaGroupDesc {
    int n_q = 0;                // 1..8 Q heads sharing this local KV group
    int S_pad = 0, valid_len = 0;
    float scale = 0.0883883476f;  // 1/sqrt(128)
    const int* q_local = nullptr;  // n_q local Q indices into q/o
    const void* q = nullptr;    // [Qc][S_pad][128] BF16
    const void* k = nullptr;    // [S_pad][128] BF16 (this group's KV head)
    const void* v = nullptr;    // [S_pad][128] BF16
    void* o = nullptr;          // [Qc][S_pad][128] BF16
};

// Build the P=2..8 head/group map: Q heads balanced with ceil, KV groups are the
// coverage interval of the card's Q range (boundary groups may be duplicated).
// Returns false if P/card is out of range.
bool gqa_build_card_map(int P, int card, GqaCardMap& map);

// Check the invariants from SPEC_gqa_attention.md §3/§8 for a map. The array
// overload also checks that the maps cover each of the 64 Q heads exactly once.
bool gqa_validate_card_map(const GqaCardMap& map, std::string* err = nullptr);
bool gqa_validate_card_maps(const GqaCardMap* maps, int count, std::string* err = nullptr);

// Validate one group descriptor against an optional card map and an optional Qc.
bool gqa_validate_group(const GqaGroupDesc& d, const GqaCardMap* map = nullptr,
                        int Qc = -1, std::string* err = nullptr);

class GqaAttention {
public:
    GqaAttention() = default;
    ~GqaAttention();

    // Load the GQA zebin and compile gqa_pack.cl. The operator creates an
    // in-order queue on `dev`; the caller keeps ownership of the context.
    void load(cl_context ctx, cl_device_id dev, const std::string& bins,
              const std::string& pack_cl);
    void destroy();
    bool loaded() const { return loaded_; }

    // Device pointers: q/k/v/o are cl_mem handles with the head-major layouts of
    // GqaGroupDesc. One local KV group per call; the caller loops over Gc.
    void run_device(const GqaGroupDesc& d, int Qc = -1, const GqaCardMap* map = nullptr);

    // Host pointers: uploads the full Qc-head Q/O buffers, runs the device path,
    // and downloads O back; only the group's q_local heads are modified (including
    // the zeroed padded rows).
    void run_host(const GqaGroupDesc& d, int Qc = -1, const GqaCardMap* map = nullptr);

private:
    void run_impl(const GqaGroupDesc& d, int Qc, const GqaCardMap* map);
    cl_context ctx_ = nullptr;
    cl_device_id dev_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program gqa_prog_ = nullptr, pack_prog_ = nullptr;
    cl_kernel k_gqa_ = nullptr, k_pack_q_ = nullptr, k_pack_k_ = nullptr;
    cl_kernel k_pack_v_ = nullptr, k_unpack_o_ = nullptr;
    cl_mem d_dummy_ = nullptr;
    bool loaded_ = false;
};

// Spec-name convenience: bind a loaded operator (thread-local) and dispatch one
// group through the device path. The runtime can replace this binding with its
// own Level Zero dispatcher.
void gqa_bind(GqaAttention* op);
void gqa_group_attention(const GqaGroupDesc& d);
