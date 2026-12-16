// Compile-type launcher for the production-shape kernel.
//
// One dispatch = 512 workgroups x 128 threads; one head = `segments` dispatches over
// disjoint key segments, with the O fp32 checkpoint restored between them. No host
// synchronisation inside a head, no Python in the launch path.
//
// Kernel ABI (xe_hpg/gen_prod.cpp):
//   0 q      bf16 panel plane, 16 KiB per workgroup (8 k16 x 8 query-block panels)
//   1 k      K plane for one head, 8 MiB = 1024 tiles x 8 KiB
//   2 v      V plane for one head, 8 MiB
//   3 o      bf16 output plane for one head, 16 KiB per workgroup ([token][d])
//   4 state  fp32 O checkpoint, 32 KiB per workgroup (shared across heads)
//   5 ml     fp32 [max, half denominator] checkpoint, 64 B per SG
//   6 den    fp32 raw softmax denominator, one value per token (256 B per workgroup),
//            written by the split partials (`first`/`middle`), consumed by the reduce
//   7 iters    n (tiles per segment) | (first_absolute_tile << 16)
//   8 phasecode  retired ABI slot: the kernel now wraps tile counters with an explicit
//              comparison against n, so this argument is ignored and passed as 0.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr)                                                              \
    do {                                                                         \
        cl_int err_ = (expr);                                                    \
        if (err_ != CL_SUCCESS) {                                                \
            std::fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #expr,  \
                         (int)err_);                                             \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5));
    return v[i];
}

struct Kernel {
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
};

int main(int argc, char** argv) {
    std::string bins = "xe_hpg/out", prefix = "prod_", ck = "uc", qpath, kpath, vpath, opath;
    std::string denpath, statepath, single;
    int blocks = 512, segments = 4, reps = 16, warm = 3, tiles = 1024, heads = 1;
    int single_seg_tiles = 0, single_first_tile = 0;  // --single range override
    bool host_only = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--bins") bins = next();
        else if (a == "--prefix") prefix = next();
        else if (a == "--ck") ck = next();
        else if (a == "--q") qpath = next();
        else if (a == "--k") kpath = next();
        else if (a == "--v") vpath = next();
        else if (a == "--o") opath = next();
        else if (a == "--den-out") denpath = next();
        else if (a == "--state-out") statepath = next();
        else if (a == "--single") single = next();
        else if (a == "--seg-tiles") single_seg_tiles = std::stoi(next());
        else if (a == "--first-tile") single_first_tile = std::stoi(next());
        else if (a == "--blocks") blocks = std::stoi(next());
        else if (a == "--segments") segments = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--tiles") tiles = std::stoi(next());
        else if (a == "--heads") heads = std::stoi(next());
        else if (a == "--host-only") host_only = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    // Segment lengths are exact: the length n only has to fit the 16-bit `iters` field
    // and divide the tile range. The old `phasecode` tile mask is retired.
    if (segments <= 0 || tiles % segments || tiles / segments > 0xffff) {
        std::fprintf(stderr, "tiles must split into %d equal segments of at most 65535 tiles\n", segments);
        return 1;
    }
    const int seg_tiles = tiles / segments;
    if (segments > 1 && (long long)(segments - 1) * seg_tiles > 0xffff) {
        std::fprintf(stderr, "first absolute tile of the last segment must fit the 16-bit iters field\n");
        return 1;
    }

    cl_platform_id platform = nullptr;
    cl_uint nplat = 0;
    CHECK(clGetPlatformIDs(1, &platform, &nplat));
    cl_device_id device = nullptr;
    cl_uint ndev = 0;
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &ndev));
    char devname[256] = {0};
    CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(devname), devname, nullptr));
    cl_int ctx_err = CL_SUCCESS;
    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &ctx_err);
    if (!ctx || ctx_err != CL_SUCCESS) { std::fprintf(stderr, "context: %d\n", (int)ctx_err); return 1; }
    const cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_int q_err = CL_SUCCESS;
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, props, &q_err);
    if (!queue || q_err != CL_SUCCESS) { std::fprintf(stderr, "queue: %d\n", (int)q_err); return 1; }

    auto load = [&](const std::string& name) {
        std::string path = bins + "/" + name + ".bin";
        auto bytes = read_file(path);
        const size_t len = bytes.size();
        const unsigned char* ptr = bytes.data();
        cl_int status = 0;
        Kernel k;
        k.program = clCreateProgramWithBinary(ctx, 1, &device, &len, &ptr, &status, nullptr);
        if (status != CL_SUCCESS) { std::fprintf(stderr, "load %s: %d\n", path.c_str(), (int)status); std::exit(1); }
        cl_int err = clBuildProgram(k.program, 1, &device, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(k.program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(k.program, device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            std::fprintf(stderr, "build %s: %d\n%s\n", path.c_str(), (int)err, log.c_str());
            std::exit(1);
        }
        k.kernel = clCreateKernel(k.program, "joint", nullptr);
        if (!k.kernel) { std::fprintf(stderr, "no kernel in %s\n", path.c_str()); std::exit(1); }
        size_t wg = 0;
        clGetKernelWorkGroupInfo(k.kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
        size_t slm = 0;
        clGetKernelWorkGroupInfo(k.kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(slm), &slm, nullptr);
        if (wg < 128 || slm != 28672) { std::fprintf(stderr, "%s: wg=%zu slm=%zu\n", path.c_str(), wg, slm); std::exit(1); }
        return k;
    };

    Kernel whole = load(prefix + "whole_def");
    Kernel first = load(prefix + "first_" + ck);
    Kernel middle = load(prefix + "middle_" + ck);
    Kernel last = load(prefix + "last_" + ck);

    const size_t q_bytes = size_t(blocks) * 16384;
    const size_t kv_bytes = size_t(tiles) * 8192;
    const size_t o_bytes = size_t(blocks) * 16384;
    const size_t state_bytes = size_t(blocks) * 16 * 2048;
    const size_t ml_bytes = size_t(blocks) * 16 * 64;

    auto make_in = [&](const std::string& path, size_t bytes, cl_mem* out_mem, const char* what) {
        if (path.empty()) {
            cl_int e;
            *out_mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
            CHECK(e);
            return;
        }
        auto data = read_file(path);
        if (data.size() < bytes) {
            // Tile the single-plane file over the requested heads (every head holds an
            // 8 MiB plane of its own in production, so the L2 footprint is per head).
            if (data.empty() || bytes % data.size()) {
                std::fprintf(stderr, "%s: %zu bytes, need %zu\n", what, data.size(), bytes);
                std::exit(1);
            }
            std::vector<uint8_t> tiled(bytes);
            for (size_t off = 0; off < bytes; off += data.size())
                std::memcpy(tiled.data() + off, data.data(), data.size());
            data.swap(tiled);
        }
        cl_int e;
        *out_mem = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, data.data(), &e);
        CHECK(e);
    };

    cl_mem d_q = nullptr, d_k = nullptr, d_v = nullptr;
    make_in(qpath, q_bytes * heads, &d_q, "q");
    // K and V are independent per-head allocations. A runtime may instead place both
    // planes in one ring; the kernel only sees the two plane base pointers.
    make_in(kpath, kv_bytes * heads, &d_k, "k");
    make_in(vpath, kv_bytes * heads, &d_v, "v");
    cl_int err;
    cl_mem d_o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, o_bytes * heads, nullptr, &err); CHECK(err);
    cl_mem d_state = clCreateBuffer(ctx, CL_MEM_READ_WRITE, state_bytes, nullptr, &err); CHECK(err);
    cl_mem d_ml = clCreateBuffer(ctx, CL_MEM_READ_WRITE, ml_bytes, nullptr, &err); CHECK(err);
    // Split-attention denominator: one fp32 per (head, workgroup, token).
    const size_t den_bytes = size_t(blocks) * 64 * sizeof(float);
    cl_mem d_den = clCreateBuffer(ctx, CL_MEM_READ_WRITE, den_bytes * heads, nullptr, &err); CHECK(err);
    // Start the checkpoint at zero so `--single middle|last` (which restore it) are
    // well-defined; production never reads it before `first` writes it.
    const uint32_t zero = 0;
    CHECK(clEnqueueFillBuffer(queue, d_state, &zero, sizeof(zero), 0, state_bytes, 0, nullptr, nullptr));
    CHECK(clFinish(queue));

    // Retired ABI slot: `gen_prod.cpp` wraps with `tile mod n` from `iters` and no longer
    // reads this. Kept so the launcher still drives the same 9-argument interface.
    const uint32_t phasecode = 0;

    // `head` selects which slice of the q/k/v/o planes this dispatch reads: the kernel
    // sees only a plane base, so the launcher hands it a sub-buffer view per head.
    std::vector<cl_mem> q_views(heads), k_views(heads), v_views(heads), o_views(heads), den_views(heads);
    for (int h = 0; h < heads; h++) {
        if (heads == 1) {  // no view needed; hand the kernel the whole allocation
            q_views[h] = d_q; k_views[h] = d_k; v_views[h] = d_v; o_views[h] = d_o;
            den_views[h] = d_den;
            continue;
        }
        cl_buffer_region rq{size_t(h) * q_bytes, q_bytes}, rk{size_t(h) * kv_bytes, kv_bytes};
        cl_buffer_region rv{size_t(h) * kv_bytes, kv_bytes}, ro{size_t(h) * o_bytes, o_bytes};
        cl_buffer_region rd{size_t(h) * den_bytes, den_bytes};
        q_views[h] = clCreateSubBuffer(d_q, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rq, &err); CHECK(err);
        k_views[h] = clCreateSubBuffer(d_k, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rk, &err); CHECK(err);
        v_views[h] = clCreateSubBuffer(d_v, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rv, &err); CHECK(err);
        o_views[h] = clCreateSubBuffer(d_o, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &ro, &err); CHECK(err);
        den_views[h] = clCreateSubBuffer(d_den, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rd, &err); CHECK(err);
    }

    // Arguments 0..8 of the production ABI (see the comment at the top of this file).
    auto set_head_args = [&](cl_kernel k, int h, uint32_t iters, uint32_t phasecode) {
        CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &q_views[h]));
        CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &k_views[h]));
        CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &v_views[h]));
        CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &o_views[h]));
        CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &d_state));
        CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &d_ml));
        CHECK(clSetKernelArg(k, 6, sizeof(cl_mem), &den_views[h]));
        CHECK(clSetKernelArg(k, 7, sizeof(uint32_t), &iters));
        CHECK(clSetKernelArg(k, 8, sizeof(uint32_t), &phasecode));
    };

    auto enqueue_head = [&](int h, std::vector<cl_event>* events) {
        for (int s = 0; s < segments; s++) {
            const uint32_t iters = uint32_t(seg_tiles) | (uint32_t(s * seg_tiles) << 16);
            cl_kernel k = (segments == 1) ? whole.kernel : (s == 0 ? first.kernel : (s == segments - 1 ? last.kernel : middle.kernel));
            set_head_args(k, h, iters, phasecode);
            const size_t global = size_t(blocks) * 128;
            const size_t lws = 128;
            cl_event ev = nullptr;
            CHECK(clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, &lws, 0, nullptr, events ? &ev : nullptr));
            if (events) events->push_back(ev);
        }
    };

    auto dump_buf = [&](cl_mem mem, size_t bytes, const std::string& path, const char* what) {
        if (path.empty()) return;
        std::vector<uint8_t> buf(bytes);
        CHECK(clEnqueueReadBuffer(queue, mem, CL_TRUE, 0, bytes, buf.data(), 0, nullptr, nullptr));
        std::ofstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); std::exit(1); }
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(bytes));
        std::printf("wrote %s (%zu bytes, %s)\n", path.c_str(), bytes, what);
    };

    // `--single VARIANT` is the ABI self-check hook: one dispatch of one segment variant
    // over the whole tile range. `--single first` produces exactly the split slot the
    // reduce consumes (raw numer in `state`, raw denominator in `den`), so the caller can
    // check `state/den == whole`. It is not used by the timing path.
    if (!single.empty()) {
        cl_kernel k = nullptr;
        if (single == "whole") k = whole.kernel;
        else if (single == "first") k = first.kernel;
        else if (single == "middle") k = middle.kernel;
        else if (single == "last") k = last.kernel;
        else { std::fprintf(stderr, "unknown --single %s\n", single.c_str()); return 1; }
        // Default range is the whole tile range; --seg-tiles/--first-tile select one
        // split slot (the `first` variant is what the split scheme dispatches).
        const int st = single_seg_tiles > 0 ? single_seg_tiles : tiles;
        if (st <= 0 || st > 0xffff || single_first_tile < 0 ||
            single_first_tile + st > tiles) {
            std::fprintf(stderr, "bad --seg-tiles %d --first-tile %d for %d tiles\n",
                         st, single_first_tile, tiles);
            return 1;
        }
        const size_t lws = 128;
        for (int h = 0; h < heads; h++) {
            set_head_args(k, h, uint32_t(st) | (uint32_t(single_first_tile) << 16),
                          phasecode);
            const size_t global = size_t(blocks) * 128;
            CHECK(clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, &lws, 0, nullptr, nullptr));
        }
        CHECK(clFinish(queue));
        std::printf("single=%s blocks=%d tiles=%d slot=[%d,%d) heads=%d\n", single.c_str(), blocks,
                    tiles, single_first_tile, single_first_tile + st, heads);
        dump_buf(d_o, o_bytes * heads, opath, "o");
        dump_buf(d_state, state_bytes, statepath, "state");
        dump_buf(d_den, den_bytes * heads, denpath, "den");
        return 0;
    }

    if (host_only) {
        // Host-side cost of one layer: 14 heads x 4 segments, no synchronisation.
        std::vector<double> host;
        for (int r = 0; r < reps; r++) {
            double t0 = now_us();
            for (int h = 0; h < heads; h++) enqueue_head(h, nullptr);
            double t1 = now_us();
            CHECK(clFinish(queue));
            host.push_back(t1 - t0);
        }
        std::printf("host_only: heads=%d segments=%d launches=%d median_us=%.1f per_launch_us=%.1f\n",
                    heads, segments, heads * segments, median(host), median(host) / (heads * segments));
        std::printf("per_layer_ms=%.3f  per_step_ms(50 layers)=%.3f\n", median(host) / 1000.0,
                    median(host) * 50 / 1e6);
        return 0;
    }

    // Warm-up.
    for (int i = 0; i < warm; i++) {
        std::vector<cl_event> ev;
        for (int h = 0; h < heads; h++) enqueue_head(h, &ev);
        clWaitForEvents((cl_uint)ev.size(), ev.data());
        for (auto e : ev) clReleaseEvent(e);
    }

    std::vector<double> spans, hosts, gaps;
    std::vector<double> per_head;
    std::vector<std::vector<double>> seg_times(segments);
    for (int r = 0; r < reps; r++) {
        std::vector<cl_event> ev;
        double t0 = now_us();
        for (int h = 0; h < heads; h++) enqueue_head(h, &ev);
        double t1 = now_us();
        CHECK(clWaitForEvents((cl_uint)ev.size(), ev.data()));
        std::vector<cl_ulong> start(ev.size()), end(ev.size());
        for (size_t i = 0; i < ev.size(); i++) {
            CHECK(clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start[i], nullptr));
            CHECK(clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end[i], nullptr));
        }
        spans.push_back(double(end.back() - start.front()) / 1e6);
        double gap = 0;
        for (size_t i = 1; i < ev.size(); i++) gap += double(start[i] - end[i - 1]) / 1e6;
        gaps.push_back(gap);
        hosts.push_back(t1 - t0);
        for (int h = 0; h < heads; h++) {
            size_t i0 = size_t(h) * segments, i1 = i0 + segments;
            per_head.push_back(double(end[i1 - 1] - start[i0]) / 1e6);
            for (int s = 0; s < segments; s++)
                seg_times[s].push_back(double(end[i0 + s] - start[i0 + s]) / 1e6);
        }
        for (auto e : ev) clReleaseEvent(e);
    }

    std::printf("device=%s blocks=%d tiles=%d segments=%d heads=%d reps=%d\n", devname, blocks, tiles,
                segments, heads, reps);
    std::printf("per_head_ms median=%.4f p10=%.4f p90=%.4f | all_heads_ms median=%.4f\n", median(per_head),
                percentile(per_head, 0.1), percentile(per_head, 0.9), median(spans));
    std::printf("segment_ms:");
    for (int s = 0; s < segments; s++) std::printf(" %.4f", median(seg_times[s]));
    std::printf("\n");
    std::printf("gap_ms median=%.4f  host_us median=%.1f (%.1f per launch, %d launches)\n", median(gaps),
                median(hosts), median(hosts) / (heads * segments), heads * segments);
    std::printf("per_layer_ms(14 heads)=%.3f  tfs_per_head=%.2f\n", 14.0 * median(per_head),
                549.756 / median(per_head));
    if (heads > 1)
        std::printf("tfs_per_head_all_heads=%.2f  (%.3f ms/head from the 14-head span)\n",
                    549.756 * heads / median(spans), median(spans) / heads);

    dump_buf(d_o, o_bytes * heads, opath, "o");
    dump_buf(d_state, state_bytes, statepath, "state");
    dump_buf(d_den, den_bytes * heads, denpath, "den");
    return 0;
}
