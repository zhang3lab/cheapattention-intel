// gqa_attn.cpp -- GQA operator host side (v1).
#define CL_TARGET_OPENCL_VERSION 300
#include "gqa_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

void cl_check(cl_int e, const char* what) {
    if (e != CL_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(e));
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

constexpr float kScale = 0.08838834764831845f; // 1/sqrt(128)

// Balanced Q-head assignment from RESEARCH_native_input_encoders.md §6.5.
int q_count_for_card(int P, int card) {
    int base = 64 / P, rem = 64 % P;
    return base + (card < rem ? 1 : 0);
}

int q_start_for_card(int P, int card) {
    int start = 0;
    for (int c = 0; c < card; c++) start += q_count_for_card(P, c);
    return start;
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

} // namespace

bool gqa_build_card_map(int P, int card, GqaCardMap& m) {
    if (P < 2 || P > 8 || card < 0 || card >= P) return false;
    m = GqaCardMap{};
    m.P = P;
    m.card = card;
    m.q_start = q_start_for_card(P, card);
    m.Qc = q_count_for_card(P, card);
    const int g0 = m.q_start / 8;
    const int g1 = (m.q_start + m.Qc - 1) / 8;
    m.Gc = g1 - g0 + 1;
    for (int lg = 0; lg < m.Gc; lg++) {
        m.kv_global[lg] = g0 + lg;
        m.group_nq[lg] = 0;
    }
    std::fill(std::begin(m.q_kv_local), std::end(m.q_kv_local), -1);
    for (int g = 0; g < 8; g++)
        for (int j = 0; j < 8; j++) m.group_q_local[g][j] = -1;
    for (int lq = 0; lq < m.Qc; lq++) {
        const int global_q = m.q_start + lq;
        const int lg = global_q / 8 - g0;
        if (lg < 0 || lg >= m.Gc || m.group_nq[lg] >= 8) return false;
        m.q_kv_local[lq] = lg;
        m.group_q_local[lg][m.group_nq[lg]++] = lq;
    }
    return true;
}

bool gqa_validate_card_map(const GqaCardMap& m, std::string* err) {
    if (m.P < 2 || m.P > 8) return fail(err, "P must be in 2..8");
    if (m.card < 0 || m.card >= m.P) return fail(err, "card must be in 0..P-1");
    const int expected_qc = q_count_for_card(m.P, m.card);
    const int expected_start = q_start_for_card(m.P, m.card);
    if (m.Qc != expected_qc) return fail(err, "Qc does not match the balanced Q-head rule");
    if (m.q_start != expected_start) return fail(err, "q_start does not match the balanced Q-head rule");
    if (m.q_start < 0 || m.q_start + m.Qc > 64) return fail(err, "Q head range out of 0..63");
    if (m.Gc < 1 || m.Gc > 8) return fail(err, "Gc must be in 1..8");
    const int g0 = m.q_start / 8;
    const int g1 = (m.q_start + m.Qc - 1) / 8;
    if (m.Gc != g1 - g0 + 1) return fail(err, "Gc does not cover the Q range");
    for (int lg = 0; lg < 8; lg++) {
        if (lg < m.Gc) {
            if (m.kv_global[lg] != g0 + lg) return fail(err, "kv_global is not the coverage interval");
            if (m.group_nq[lg] < 1 || m.group_nq[lg] > 8) return fail(err, "group_nq must be in 1..8");
        } else if (m.kv_global[lg] != 0 || m.group_nq[lg] != 0) {
            return fail(err, "unused local groups must be zero");
        }
        for (int j = 0; j < 8; j++) {
            if (j < m.group_nq[lg]) {
                const int lq = m.group_q_local[lg][j];
                if (lq < 0 || lq >= m.Qc) return fail(err, "group_q_local out of range");
            } else if (m.group_q_local[lg][j] != -1) {
                return fail(err, "unused group_q_local slots must be -1");
            }
        }
    }
    int covered = 0;
    std::vector<int> seen(m.Qc, 0);
    for (int lq = 0; lq < m.Qc; lq++) {
        const int lg = m.q_kv_local[lq];
        if (lg < 0 || lg >= m.Gc) return fail(err, "q_kv_local out of range");
        if (m.q_start + lq < 0 || (m.q_start + lq) / 8 != m.kv_global[lg])
            return fail(err, "q head's group is not in the card's KV list");
        if (seen[lq]++) return fail(err, "duplicate local Q head in q_kv_local");
    }
    for (int lg = 0; lg < m.Gc; lg++) {
        for (int j = 0; j < m.group_nq[lg]; j++) {
            const int lq = m.group_q_local[lg][j];
            if (m.q_kv_local[lq] != lg) return fail(err, "group_q_local/q_kv_local disagree");
            covered++;
        }
    }
    if (covered != m.Qc) return fail(err, "Q heads are not covered exactly once");
    return true;
}

bool gqa_validate_card_maps(const GqaCardMap* maps, int count, std::string* err) {
    if (count < 2 || count > 8) return fail(err, "card count must be 2..8");
    std::vector<int> owner(64, -1);
    for (int c = 0; c < count; c++) {
        if (maps[c].P != count || maps[c].card != c)
            return fail(err, "map P/card mismatch");
        if (!gqa_validate_card_map(maps[c], err)) return false;
        for (int lq = 0; lq < maps[c].Qc; lq++) {
            const int q = maps[c].q_start + lq;
            if (owner[q] != -1) return fail(err, "Q head appears on more than one card");
            owner[q] = c;
        }
    }
    for (int q = 0; q < 64; q++)
        if (owner[q] == -1) return fail(err, "Q head is missing from all cards");
    return true;
}

bool gqa_validate_group(const GqaGroupDesc& d, const GqaCardMap* map, int Qc,
                        std::string* err) {
    if (d.n_q < 1 || d.n_q > 8) return fail(err, "n_q must be in 1..8");
    if (d.S_pad <= 0 || d.valid_len <= 0 || d.valid_len > d.S_pad)
        return fail(err, "need 0 < valid_len <= S_pad");
    if (d.S_pad % 64 != 0) return fail(err, "S_pad must be a multiple of 64");
    if (map && Qc > 0 && Qc != map->Qc)
        return fail(err, "Qc does not match the card map");
    if (map && d.S_pad % (map->P * 64) != 0)
        return fail(err, "S_pad must be a multiple of P*64");
    if (!(std::fabs(d.scale - kScale) < 1e-6f))
        return fail(err, "scale must be 1/sqrt(128) (v1 has no scale parameter)");
    if (!d.q_local || !d.q || !d.k || !d.v || !d.o) return fail(err, "null pointer");
    std::vector<int> seen(64, 0);
    for (int i = 0; i < d.n_q; i++) {
        const int q = d.q_local[i];
        if (q < 0 || q >= 64) return fail(err, "q_local out of range");
        if (Qc > 0 && q >= Qc) return fail(err, "q_local out of Qc range");
        if (seen[q]++) return fail(err, "duplicate q_local");
    }
    if (map) {
        bool match = false;
        for (int lg = 0; lg < map->Gc && !match; lg++) {
            if (map->group_nq[lg] != d.n_q) continue;
            bool same = true;
            for (int j = 0; j < d.n_q; j++)
                if (map->group_q_local[lg][j] != d.q_local[j]) { same = false; break; }
            match = same;
        }
        if (!match) return fail(err, "q_local is not one of the card map's local groups");
    }
    return true;
}

GqaAttention::~GqaAttention() { destroy(); }

void GqaAttention::destroy() {
    auto rel_k = [](cl_kernel& k) { if (k) clReleaseKernel(k); k = nullptr; };
    rel_k(k_gqa_); rel_k(k_pack_q_); rel_k(k_pack_k_); rel_k(k_pack_v_); rel_k(k_unpack_o_);
    if (gqa_prog_) clReleaseProgram(gqa_prog_);
    if (pack_prog_) clReleaseProgram(pack_prog_);
    if (d_dummy_) clReleaseMemObject(d_dummy_);
    if (queue_) clReleaseCommandQueue(queue_);
    gqa_prog_ = pack_prog_ = nullptr;
    d_dummy_ = nullptr;
    queue_ = nullptr;
    ctx_ = nullptr;
    dev_ = nullptr;
    loaded_ = false;
}

void GqaAttention::load(cl_context ctx, cl_device_id dev, const std::string& bins,
                        const std::string& pack_cl) {
    destroy();
    ctx_ = ctx;
    dev_ = dev;
    cl_int e = CL_SUCCESS;
    queue_ = clCreateCommandQueueWithProperties(ctx, dev, nullptr, &e);
    cl_check(e, "clCreateCommandQueueWithProperties");

    // GQA zebin.
    {
        auto bytes = read_file(bins + "/gqa_whole_def.bin");
        const size_t len = bytes.size();
        const unsigned char* ptr = bytes.data();
        gqa_prog_ = clCreateProgramWithBinary(ctx, 1, &dev, &len, &ptr, &e, nullptr);
        cl_check(e, "clCreateProgramWithBinary(gqa)");
        e = clBuildProgram(gqa_prog_, 1, &dev, nullptr, nullptr, nullptr);
        if (e != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(gqa_prog_, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(gqa_prog_, dev, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            throw std::runtime_error("build gqa kernel failed: " + log);
        }
        k_gqa_ = clCreateKernel(gqa_prog_, "joint", &e);
        cl_check(e, "clCreateKernel(joint)");
        size_t wg = 0, slm = 0;
        clGetKernelWorkGroupInfo(k_gqa_, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
        clGetKernelWorkGroupInfo(k_gqa_, dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(slm), &slm, nullptr);
        if (wg < 128 || slm != 28672)
            throw std::runtime_error("gqa kernel resource mismatch");
    }
    // Pack kernels are compiled from source at load time in v1.
    {
        auto pack_bytes = read_file(pack_cl);
        std::string src(pack_bytes.begin(), pack_bytes.end());
        const char* ptr = src.c_str();
        size_t len = src.size();
        pack_prog_ = clCreateProgramWithSource(ctx, 1, &ptr, &len, &e);
        cl_check(e, "clCreateProgramWithSource(gqa_pack)");
        e = clBuildProgram(pack_prog_, 1, &dev, "-cl-std=CL2.0", nullptr, nullptr);
        if (e != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(pack_prog_, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(pack_prog_, dev, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            throw std::runtime_error("build gqa_pack failed: " + log);
        }
        k_pack_q_ = clCreateKernel(pack_prog_, "gqa_pack_q", &e); cl_check(e, "clCreateKernel(gqa_pack_q)");
        k_pack_k_ = clCreateKernel(pack_prog_, "gqa_pack_k", &e); cl_check(e, "clCreateKernel(gqa_pack_k)");
        k_pack_v_ = clCreateKernel(pack_prog_, "gqa_pack_v", &e); cl_check(e, "clCreateKernel(gqa_pack_v)");
        k_unpack_o_ = clCreateKernel(pack_prog_, "gqa_unpack_o", &e); cl_check(e, "clCreateKernel(gqa_unpack_o)");
    }
    d_dummy_ = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64, nullptr, &e);
    cl_check(e, "clCreateBuffer(dummy)");
    loaded_ = true;
}

void GqaAttention::run_impl(const GqaGroupDesc& d, int Qc, const GqaCardMap* map) {
    if (!loaded_) throw std::runtime_error("GqaAttention not loaded");
    if (map && Qc <= 0) Qc = map->Qc;
    std::string err;
    if (!gqa_validate_group(d, map, Qc, &err)) throw std::runtime_error(err);
    const int num_wg = (d.valid_len + 7) / 8;
    const int num_tiles = (d.valid_len + 31) / 32;
    cl_mem q_raw = reinterpret_cast<cl_mem>(const_cast<void*>(d.q));
    cl_mem k_raw = reinterpret_cast<cl_mem>(const_cast<void*>(d.k));
    cl_mem v_raw = reinterpret_cast<cl_mem>(const_cast<void*>(d.v));
    cl_mem o_raw = reinterpret_cast<cl_mem>(d.o);
    if (!q_raw || !k_raw || !v_raw || !o_raw) throw std::runtime_error("null cl_mem");

    cl_int e = CL_SUCCESS;
    cl_mem q_plane = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, (size_t)num_wg * 16384, nullptr, &e);
    cl_check(e, "clCreateBuffer(q_plane)");
    cl_mem k_plane = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, (size_t)num_tiles * 8192, nullptr, &e);
    cl_check(e, "clCreateBuffer(k_plane)");
    cl_mem v_plane = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, (size_t)num_tiles * 8192, nullptr, &e);
    cl_check(e, "clCreateBuffer(v_plane)");
    cl_mem o_plane = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, (size_t)num_wg * 16384, nullptr, &e);
    cl_check(e, "clCreateBuffer(o_plane)");
    cl_mem q_local_dev = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        (size_t)d.n_q * sizeof(cl_int),
                                        const_cast<int*>(d.q_local), &e);
    cl_check(e, "clCreateBuffer(q_local)");

    auto release = [&]() {
        clReleaseMemObject(q_plane); clReleaseMemObject(k_plane);
        clReleaseMemObject(v_plane); clReleaseMemObject(o_plane);
        clReleaseMemObject(q_local_dev);
    };
    try {
        // Q panels.
        cl_int arg = 0;
        cl_check(clSetKernelArg(k_pack_q_, 0, sizeof(cl_mem), &q_raw), "arg q");
        arg = d.S_pad;
        cl_check(clSetKernelArg(k_pack_q_, 1, sizeof(cl_int), &arg), "arg S_pad");
        cl_check(clSetKernelArg(k_pack_q_, 2, sizeof(cl_mem), &q_local_dev), "arg q_local");
        arg = d.n_q;
        cl_check(clSetKernelArg(k_pack_q_, 3, sizeof(cl_int), &arg), "arg n_q");
        arg = d.valid_len;
        cl_check(clSetKernelArg(k_pack_q_, 4, sizeof(cl_int), &arg), "arg valid_len");
        cl_check(clSetKernelArg(k_pack_q_, 5, sizeof(cl_mem), &q_plane), "arg q_plane");
        size_t g = (size_t)num_wg * 4096, l = 64;
        cl_check(clEnqueueNDRangeKernel(queue_, k_pack_q_, 1, nullptr, &g, &l, 0, nullptr, nullptr), "pack_q");

        // K/V tiles (row_stride = 128 BF16 elements).
        auto pack_kv = [&](cl_kernel k, cl_mem raw, cl_mem dst, const char* what) {
            int stride = 128;
            unsigned ndwords = (unsigned)num_tiles * 2048u;
            cl_check(clSetKernelArg(k, 0, sizeof(cl_mem), &raw), what);
            cl_check(clSetKernelArg(k, 1, sizeof(cl_int), &stride), what);
            cl_check(clSetKernelArg(k, 2, sizeof(cl_mem), &dst), what);
            cl_check(clSetKernelArg(k, 3, sizeof(cl_uint), &ndwords), what);
            size_t g2 = ndwords, l2 = 64;
            cl_check(clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &g2, &l2, 0, nullptr, nullptr), what);
        };
        pack_kv(k_pack_k_, k_raw, k_plane, "pack_k");
        pack_kv(k_pack_v_, v_raw, v_plane, "pack_v");

        // One GQA dispatch for this local KV group.
        cl_mem dummy = d_dummy_;
        uint32_t zero = 0, phasecode = (uint32_t)d.valid_len;
        cl_check(clSetKernelArg(k_gqa_, 0, sizeof(cl_mem), &q_plane), "gqa arg0");
        cl_check(clSetKernelArg(k_gqa_, 1, sizeof(cl_mem), &k_plane), "gqa arg1");
        cl_check(clSetKernelArg(k_gqa_, 2, sizeof(cl_mem), &v_plane), "gqa arg2");
        cl_check(clSetKernelArg(k_gqa_, 3, sizeof(cl_mem), &o_plane), "gqa arg3");
        cl_check(clSetKernelArg(k_gqa_, 4, sizeof(cl_mem), &dummy), "gqa arg4");
        cl_check(clSetKernelArg(k_gqa_, 5, sizeof(cl_mem), &dummy), "gqa arg5");
        cl_check(clSetKernelArg(k_gqa_, 6, sizeof(cl_mem), &dummy), "gqa arg6");
        cl_check(clSetKernelArg(k_gqa_, 7, sizeof(uint32_t), &zero), "gqa arg7");
        cl_check(clSetKernelArg(k_gqa_, 8, sizeof(uint32_t), &phasecode), "gqa arg8");
        size_t gg = (size_t)num_wg * 128, lg = 128;
        cl_check(clEnqueueNDRangeKernel(queue_, k_gqa_, 1, nullptr, &gg, &lg, 0, nullptr, nullptr), "gqa");

        // Packed O -> head-major O for this group's q_local heads (pad rows -> 0).
        cl_check(clSetKernelArg(k_unpack_o_, 0, sizeof(cl_mem), &o_plane), "unpack arg0");
        cl_check(clSetKernelArg(k_unpack_o_, 1, sizeof(cl_mem), &o_raw), "unpack arg1");
        arg = d.S_pad;
        cl_check(clSetKernelArg(k_unpack_o_, 2, sizeof(cl_int), &arg), "unpack arg2");
        cl_check(clSetKernelArg(k_unpack_o_, 3, sizeof(cl_mem), &q_local_dev), "unpack arg3");
        arg = d.n_q;
        cl_check(clSetKernelArg(k_unpack_o_, 4, sizeof(cl_int), &arg), "unpack arg4");
        arg = d.valid_len;
        cl_check(clSetKernelArg(k_unpack_o_, 5, sizeof(cl_int), &arg), "unpack arg5");
        size_t ug = (size_t)d.n_q * (size_t)d.S_pad * 64, ul = 64;
        cl_check(clEnqueueNDRangeKernel(queue_, k_unpack_o_, 1, nullptr, &ug, &ul, 0, nullptr, nullptr), "unpack");
        cl_check(clFinish(queue_), "clFinish");
    } catch (...) {
        release();
        throw;
    }
    release();
}

void GqaAttention::run_device(const GqaGroupDesc& d, int Qc, const GqaCardMap* map) { run_impl(d, Qc, map); }

void GqaAttention::run_host(const GqaGroupDesc& d, int Qc, const GqaCardMap* map) {
    if (map && Qc <= 0) Qc = map->Qc;
    std::string err;
    if (!gqa_validate_group(d, map, Qc, &err)) throw std::runtime_error(err);
    if (!d.q_local) throw std::runtime_error("q_local is null");
    int max_head = 0;
    for (int i = 0; i < d.n_q; i++) max_head = std::max(max_head, d.q_local[i]);
    const int heads = Qc > 0 ? Qc : (max_head + 1);
    if (Qc > 0 && max_head >= Qc) throw std::runtime_error("q_local out of Qc range");
    const size_t q_bytes = (size_t)heads * d.S_pad * 128 * 2;
    const size_t kv_bytes = (size_t)d.S_pad * 128 * 2;
    cl_int e = CL_SUCCESS;
    cl_mem q = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, q_bytes,
                              const_cast<void*>(d.q), &e);
    cl_check(e, "run_host q");
    cl_mem k = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, kv_bytes,
                              const_cast<void*>(d.k), &e);
    cl_check(e, "run_host k");
    cl_mem v = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, kv_bytes,
                              const_cast<void*>(d.v), &e);
    cl_check(e, "run_host v");
    cl_mem o = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, q_bytes, d.o, &e);
    cl_check(e, "run_host o");
    try {
        GqaGroupDesc dd = d;
        dd.q = q; dd.k = k; dd.v = v; dd.o = o;
        run_device(dd, heads, map);
        cl_check(clEnqueueReadBuffer(queue_, o, CL_TRUE, 0, q_bytes, d.o, 0, nullptr, nullptr),
                 "run_host read o");
    } catch (...) {
        clReleaseMemObject(q); clReleaseMemObject(k); clReleaseMemObject(v); clReleaseMemObject(o);
        throw;
    }
    clReleaseMemObject(q); clReleaseMemObject(k); clReleaseMemObject(v); clReleaseMemObject(o);
}

namespace {
thread_local GqaAttention* g_bound = nullptr;
}

void gqa_bind(GqaAttention* op) { g_bound = op; }

void gqa_group_attention(const GqaGroupDesc& d) {
    if (!g_bound) throw std::runtime_error("gqa_group_attention: no GqaAttention bound");
    g_bound->run_device(d);
}
