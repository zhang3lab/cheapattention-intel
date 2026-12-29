// GQA kernel bring-up launcher.
//
// Drives `xe_hpg/out_gqa/gqa_whole_def.bin` (see xe_hpg/gen_prod.cpp --gqa). The
// kernel's 9-argument ABI is unchanged from the H3 production kernel except that
//   * `iters` is ignored (the tile count is groupID/4 + 1), and
//   * `phasecode` carries valid_len.
// One workgroup owns 8 query tokens x 8 Q-head slots (row = head_slot*8 + token);
// the input planes are the H3 panel/tile formats built for that row order. This
// launcher deliberately consumes already-packed planes so it can validate the
// kernel independently of the host-side GQA packer.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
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

int main(int argc, char** argv) {
    std::string bins = "xe_hpg/out_gqa", qpath, kpath, vpath, opath;
    int num_wg = 0, valid_len = 0, reps = 1, warm = 0, device_index = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--bins") bins = next();
        else if (a == "--q") qpath = next();
        else if (a == "--k") kpath = next();
        else if (a == "--v") vpath = next();
        else if (a == "--o") opath = next();
        else if (a == "--num-wg") num_wg = std::stoi(next());
        else if (a == "--valid-len") valid_len = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--device") device_index = std::stoi(next());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (num_wg <= 0 || valid_len <= 0 || valid_len > num_wg * 8) {
        std::fprintf(stderr, "need 0 < valid_len <= num_wg*8\n");
        return 1;
    }
    const int num_tiles = (num_wg - 1) / 4 + 1;
    if ((valid_len + 31) / 32 > num_tiles) {
        std::fprintf(stderr, "valid_len needs more tiles than num_wg provides\n");
        return 1;
    }

    cl_platform_id platform = nullptr;
    cl_uint nplat = 0;
    CHECK(clGetPlatformIDs(1, &platform, &nplat));
    cl_uint ndev = 0;
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev));
    if (device_index < 0 || device_index >= (int)ndev) {
        std::fprintf(stderr, "device %d of %u\n", device_index, ndev);
        return 1;
    }
    std::vector<cl_device_id> devices(ndev);
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, ndev, devices.data(), &ndev));
    cl_device_id device = devices[device_index];
    char devname[256] = {0};
    CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(devname), devname, nullptr));
    cl_int err = CL_SUCCESS;
    cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (!ctx || err != CL_SUCCESS) { std::fprintf(stderr, "context: %d\n", (int)err); return 1; }
    const cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, props, &err);
    if (!queue || err != CL_SUCCESS) { std::fprintf(stderr, "queue: %d\n", (int)err); return 1; }

    auto load = [&](const std::string& name) {
        const std::string path = bins + "/" + name + ".bin";
        auto bytes = read_file(path);
        const size_t len = bytes.size();
        const unsigned char* ptr = bytes.data();
        cl_int status = 0;
        cl_program program = clCreateProgramWithBinary(ctx, 1, &device, &len, &ptr, &status, nullptr);
        if (status != CL_SUCCESS) { std::fprintf(stderr, "load %s: %d\n", path.c_str(), (int)status); std::exit(1); }
        cl_int e = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (e != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            std::fprintf(stderr, "build %s: %d\n%s\n", path.c_str(), (int)e, log.c_str());
            std::exit(1);
        }
        cl_kernel kernel = clCreateKernel(program, "joint", nullptr);
        if (!kernel) { std::fprintf(stderr, "no kernel in %s\n", path.c_str()); std::exit(1); }
        size_t wg = 0, slm = 0;
        clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
        clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(slm), &slm, nullptr);
        if (wg < 128 || slm != 28672) { std::fprintf(stderr, "%s: wg=%zu slm=%zu\n", path.c_str(), wg, slm); std::exit(1); }
        return kernel;
    };
    cl_kernel kernel = load("gqa_whole_def");

    const size_t q_bytes = size_t(num_wg) * 16384;
    const size_t kv_bytes = size_t(num_tiles) * 8192;
    const size_t o_bytes = size_t(num_wg) * 16384;
    auto input = [&](const std::string& path, size_t bytes, const char* what) {
        auto data = read_file(path);
        if (data.size() != bytes) {
            std::fprintf(stderr, "%s: %zu bytes, need %zu\n", what, data.size(), bytes);
            std::exit(1);
        }
        cl_int e;
        cl_mem mem = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, data.data(), &e);
        CHECK(e);
        return mem;
    };
    cl_mem d_q = input(qpath, q_bytes, "q");
    cl_mem d_k = input(kpath, kv_bytes, "k");
    cl_mem d_v = input(vpath, kv_bytes, "v");
    cl_mem d_o = nullptr, d_dummy = nullptr;
    d_o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, o_bytes, nullptr, &err); CHECK(err);
    d_dummy = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64, nullptr, &err); CHECK(err);

    const uint32_t iters = 0, phasecode = uint32_t(valid_len);
    CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_q));
    CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_k));
    CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_v));
    CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_o));
    CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_dummy));
    CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem), &d_dummy));
    CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem), &d_dummy));
    CHECK(clSetKernelArg(kernel, 7, sizeof(uint32_t), &iters));
    CHECK(clSetKernelArg(kernel, 8, sizeof(uint32_t), &phasecode));

    const size_t global = size_t(num_wg) * 128, lws = 128;
    for (int i = 0; i < warm; i++)
        CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &lws, 0, nullptr, nullptr));
    CHECK(clFinish(queue));
    std::vector<double> times;
    for (int i = 0; i < std::max(reps, 1); i++) {
        cl_event ev = nullptr;
        CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &lws, 0, nullptr, &ev));
        CHECK(clWaitForEvents(1, &ev));
        cl_ulong start = 0, end = 0;
        CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr));
        CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr));
        times.push_back(double(end - start) / 1e6);
        clReleaseEvent(ev);
    }
    std::sort(times.begin(), times.end());
    const double median_ms = times[times.size() / 2];
    const double min_ms = times.front();
    const double max_ms = times.back();

    std::vector<uint8_t> out(o_bytes);
    CHECK(clEnqueueReadBuffer(queue, d_o, CL_TRUE, 0, o_bytes, out.data(), 0, nullptr, nullptr));
    if (!opath.empty()) {
        std::ofstream f(opath, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot write %s\n", opath.c_str()); return 1; }
        f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(o_bytes));
    }
    std::printf("device=%s num_wg=%d valid_len=%d tiles=%d kernel_ms=%.4f "
                "kernel_ms_min=%.4f kernel_ms_max=%.4f reps=%d\n",
                devname, num_wg, valid_len, num_tiles, median_ms, min_ms, max_ms, reps);
    return 0;
}
