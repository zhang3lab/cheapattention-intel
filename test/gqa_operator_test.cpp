// gqa_operator_test.cpp -- map checks and one-group GQA operator driver.
//
//   --map P            print and validate the P=2..8 card maps
//   --map-test         validate all P=2..8 maps and the cross-card Q coverage
//   --q/--k/--v/--o    raw BF16 files; the group is packed and run on the GPU
//
// The tensor files are the head-major SPEC_gqa_attention.md contract:
//   q,o : [Qc][S_pad][128] bf16
//   k,v : [S_pad][128] bf16  (one local KV group)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gqa_attn.h"

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)bytes);
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static void print_map(int P) {
    std::vector<GqaCardMap> maps(P);
    for (int c = 0; c < P; c++) {
        if (!gqa_build_card_map(P, c, maps[c])) throw std::runtime_error("build map failed");
    }
    std::string err;
    if (!gqa_validate_card_maps(maps.data(), P, &err)) throw std::runtime_error(err);
    std::printf("P=%d\n", P);
    for (int c = 0; c < P; c++) {
        const auto& m = maps[c];
        std::printf("MAP P=%d card=%d q_start=%d Qc=%d Gc=%d kv=", P, c, m.q_start, m.Qc, m.Gc);
        for (int g = 0; g < m.Gc; g++) std::printf("%s%d", g ? "," : "", m.kv_global[g]);
        std::printf(" nq=");
        for (int g = 0; g < m.Gc; g++) std::printf("%s%d", g ? "," : "", m.group_nq[g]);
        std::printf(" qlocal=");
        for (int g = 0; g < m.Gc; g++) {
            if (g) std::printf(";");
            for (int j = 0; j < m.group_nq[g]; j++)
                std::printf("%s%d", j ? "," : "", m.group_q_local[g][j]);
        }
        std::printf("\n");
    }
}

int main(int argc, char** argv) {
    std::string bins = "xe_hpg/out_gqa", pack = "test/gqa_pack.cl";
    std::string qpath, kpath, vpath, opath, qlocal_arg;
    int map_p = 0, S_pad = 0, valid_len = 0, n_q = 0, Qc = 0, P_arg = 0, card_arg = 0;
    int device_index = 0;
    bool map_test = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--bins") bins = next();
        else if (a == "--pack") pack = next();
        else if (a == "--q") qpath = next();
        else if (a == "--k") kpath = next();
        else if (a == "--v") vpath = next();
        else if (a == "--o") opath = next();
        else if (a == "--S-pad") S_pad = std::stoi(next());
        else if (a == "--valid-len") valid_len = std::stoi(next());
        else if (a == "--n-q") n_q = std::stoi(next());
        else if (a == "--q-local") qlocal_arg = next();
        else if (a == "--Qc") Qc = std::stoi(next());
        else if (a == "--map") map_p = std::stoi(next());
        else if (a == "--P") P_arg = std::stoi(next());
        else if (a == "--device") device_index = std::stoi(next());
        else if (a == "--card") card_arg = std::stoi(next());
        else if (a == "--map-test") map_test = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    try {
        if (map_p) { print_map(map_p); return 0; }
        if (map_test) {
            for (int P = 2; P <= 8; P++) print_map(P);
            std::printf("map-test OK\n");
            return 0;
        }
        if (qpath.empty() || kpath.empty() || vpath.empty() || opath.empty() ||
            S_pad <= 0 || valid_len <= 0 || n_q <= 0 || qlocal_arg.empty()) {
            std::fprintf(stderr, "map mode needs --map/--map-test; group mode needs "
                                 "--q --k --v --o --S-pad --valid-len --n-q --q-local\n");
            return 1;
        }
        const std::vector<int> qlocal = parse_list(qlocal_arg);
        if ((int)qlocal.size() != n_q) throw std::runtime_error("q-local length != n-q");
        if (Qc <= 0) throw std::runtime_error("group mode needs --Qc");
        const size_t q_bytes = (size_t)Qc * S_pad * 128 * 2;
        const size_t kv_bytes = (size_t)S_pad * 128 * 2;
        auto qbytes = read_file(qpath), kbytes = read_file(kpath), vbytes = read_file(vpath);
        if (qbytes.size() != q_bytes) throw std::runtime_error("q file size mismatch");
        if (kbytes.size() != kv_bytes) throw std::runtime_error("k file size mismatch");
        if (vbytes.size() != kv_bytes) throw std::runtime_error("v file size mismatch");
        std::vector<uint8_t> obytes(q_bytes, 0);

        cl_platform_id platform = nullptr;
        cl_uint nplat = 0;
        if (clGetPlatformIDs(1, &platform, &nplat) != CL_SUCCESS || nplat == 0)
            throw std::runtime_error("no OpenCL platform");
        cl_uint ndev = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0)
            throw std::runtime_error("no OpenCL GPU");
        if (device_index < 0 || device_index >= (int)ndev)
            throw std::runtime_error("device index out of range");
        std::vector<cl_device_id> devs(ndev);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, ndev, devs.data(), &ndev) != CL_SUCCESS)
            throw std::runtime_error("clGetDeviceIDs failed");
        cl_device_id dev = devs[device_index];
        cl_int e = CL_SUCCESS;
        cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
        if (!ctx || e != CL_SUCCESS) throw std::runtime_error("clCreateContext failed");
        GqaAttention op;
        op.load(ctx, dev, bins, pack);
        GqaGroupDesc d;
        d.n_q = n_q;
        d.S_pad = S_pad;
        d.valid_len = valid_len;
        d.scale = 0.08838834764831845f;
        d.q_local = qlocal.data();
        d.q = qbytes.data();
        d.k = kbytes.data();
        d.v = vbytes.data();
        d.o = obytes.data();
        GqaCardMap card_map;
        const GqaCardMap* map_ptr = nullptr;
        if (P_arg) {
            if (!gqa_build_card_map(P_arg, card_arg, card_map))
                throw std::runtime_error("invalid --P/--card");
            map_ptr = &card_map;
        }
        op.run_host(d, Qc, map_ptr);
        write_file(opath, obytes.data(), obytes.size());
        std::printf("ok n_q=%d S_pad=%d valid_len=%d Qc=%d\n", n_q, S_pad, valid_len, Qc);
        op.destroy();
        clReleaseContext(ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return 0;
}
