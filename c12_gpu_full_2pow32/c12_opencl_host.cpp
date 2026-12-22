// c12_opencl_host.cpp — Dynamic OpenCL Host + Reference Emitter for Cicada 3301 C12 Full-2^32 Sweeps
// Compiles standalone on Windows (MSVC cl.exe /O2 /arch:AVX2 /EHsc /std:c++17) and POSIX (g++ -O3 -std=c++17 ... -ldl).

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Minimal OpenCL 1.2 ABI typedefs (standard Khronos C ABI on Windows x64)
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef uint32_t cl_platform_info;
typedef uint32_t cl_device_info;
typedef uint32_t cl_program_build_info;
typedef uint32_t cl_bool;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;

#define CL_SUCCESS 0
#define CL_TRUE 1
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_COPY_HOST_PTR (1 << 5)

struct OpenCLAPI {
#ifdef _WIN32
    HMODULE dll = nullptr;
#else
    void *dll = nullptr;
#endif
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void(*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void(*)(cl_program, void*), void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;

    bool load() {
#ifdef _WIN32
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) return false;
        #define LOAD_SYM(name) name = reinterpret_cast<decltype(name)>(GetProcAddress(dll, #name)); if (!name) return false
#else
        const char *cands[] = {
            "libOpenCL.so.1",
            "libOpenCL.so",
            "/System/Library/Frameworks/OpenCL.framework/OpenCL",
        };
        for (const char *lib : cands) {
            dll = dlopen(lib, RTLD_LAZY);
            if (dll) break;
        }
        if (!dll) return false;
        #define LOAD_SYM(name) name = reinterpret_cast<decltype(name)>(dlsym(dll, #name)); if (!name) return false
#endif
        LOAD_SYM(clGetPlatformIDs);
        LOAD_SYM(clGetDeviceIDs);
        LOAD_SYM(clGetDeviceInfo);
        LOAD_SYM(clCreateContext);
        LOAD_SYM(clCreateCommandQueue);
        LOAD_SYM(clCreateBuffer);
        LOAD_SYM(clEnqueueWriteBuffer);
        LOAD_SYM(clEnqueueReadBuffer);
        LOAD_SYM(clCreateProgramWithSource);
        LOAD_SYM(clBuildProgram);
        LOAD_SYM(clGetProgramBuildInfo);
        LOAD_SYM(clCreateKernel);
        LOAD_SYM(clSetKernelArg);
        LOAD_SYM(clEnqueueNDRangeKernel);
        LOAD_SYM(clFinish);
        LOAD_SYM(clReleaseKernel);
        LOAD_SYM(clReleaseProgram);
        LOAD_SYM(clReleaseMemObject);
        LOAD_SYM(clReleaseCommandQueue);
        LOAD_SYM(clReleaseContext);
        #undef LOAD_SYM
        return true;
    }
};

static constexpr uint32_t P5 = 20511149u; // 29^5
static constexpr int NR = 64;
static constexpr int MAX_HITS = 16384;

struct HitRecord {
    uint32_t seed;
    uint32_t packed_meta;
    int32_t  pos;
    int32_t  emitted_len;
};

static inline uint32_t code5(const int *e) {
    return ((((uint32_t)e[0] * 29u + (uint32_t)e[1]) * 29u + (uint32_t)e[2]) * 29u + (uint32_t)e[3]) * 29u + (uint32_t)e[4];
}

// Host reference emitter for --emit verification & planted controls
static void emit_host_mt19937_std(uint32_t seed, int m, int red, int direct, std::vector<int> &out) {
    uint32_t mt[624];
    mt[0] = seed;
    for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
    uint32_t raw[NR];
    for (int kk = 0; kk < NR; kk++) {
        uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        uint32_t z = mt[kk + 397] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        z ^= (z >> 11); z ^= (z << 7) & 0x9d2c5680u; z ^= (z << 15) & 0xefc60000u; z ^= (z >> 18);
        raw[kk] = z;
    }
    uint32_t mask = (m <= 32) ? 31u : 63u;
    int last = -1;
    out.clear();
    for (int k = 0; k < NR; k++) {
        uint32_t r = raw[k];
        int x;
        if (red == 0) x = (int)(r % (uint32_t)m);
        else if (red == 1) x = (int)(((uint64_t)r * (uint64_t)m) >> 32);
        else { x = (int)(r & mask); if (x >= m) continue; }
        if (!direct) {
            if (x == last) continue;
            last = x;
            if (x < 29) out.push_back(x);
        } else {
            if (x < 29) out.push_back(x);
        }
    }
}

static void emit_host_cpython3(uint32_t seed, int m, int direct, std::vector<int> &out) {
    uint32_t mt[624];
    mt[0] = 19650218u;
    for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
    int i = 1;
    for (int k = 624; k > 0; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + seed;
        if (++i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    for (int k = 623; k > 0; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        if (++i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;
    uint32_t shift = (m < 32) ? 27u : 26u;
    int last = -1;
    out.clear();
    for (int kk = 0; kk < NR; kk++) {
        uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        uint32_t z = mt[kk + 397] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        z ^= (z >> 11); z ^= (z << 7) & 0x9d2c5680u; z ^= (z << 15) & 0xefc60000u; z ^= (z >> 18);
        int x = (int)(z >> shift);
        if (x >= m) continue;
        if (!direct) {
            if (x == last) continue;
            last = x;
            if (x < 29) out.push_back(x);
        } else {
            if (x < 29) out.push_back(x);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  c12_opencl_host emit <mt19937_std|cpython3> <seed> <m> <red> <direct>\n"
                  << "  c12_opencl_host sweep <stream.txt> <kernels.cl> <kernel_name> <seed_lo> <seed_hi> <chunk_pow2> [json_out]\n";
        return 2;
    }

    std::string mode = argv[1];
    if (mode == "emit") {
        if (argc < 7) return 2;
        std::string gname = argv[2];
        uint32_t seed = (uint32_t)std::strtoull(argv[3], nullptr, 10);
        int m = std::atoi(argv[4]);
        int red = std::atoi(argv[5]);
        int direct = std::atoi(argv[6]);
        std::vector<int> out;
        if (gname == "mt19937_std") emit_host_mt19937_std(seed, m, red, direct, out);
        else if (gname == "cpython3") emit_host_cpython3(seed, m, direct, out);
        else { std::cerr << "Unknown emit gen\n"; return 2; }
        for (size_t i = 0; i < out.size(); i++) {
            std::printf("%d%c", out[i], (i + 1 == out.size()) ? '\n' : ' ');
        }
        return 0;
    }

    if (mode != "sweep" || argc < 8) {
        std::cerr << "Invalid sweep args\n";
        return 2;
    }

    std::string stream_path = argv[2];
    std::string cl_path = argv[3];
    std::string kernel_name = argv[4];
    uint64_t seed_lo = std::strtoull(argv[5], nullptr, 10);
    uint64_t seed_hi = std::strtoull(argv[6], nullptr, 10);
    int chunk_pow2 = std::atoi(argv[7]);
    std::string json_out = (argc >= 9) ? argv[8] : "";

    // Load stream
    std::vector<int32_t> T;
    {
        std::ifstream fs(stream_path);
        if (!fs) { std::cerr << "Cannot open stream: " << stream_path << "\n"; return 2; }
        int v;
        while (fs >> v) T.push_back(v);
    }
    int TN = (int)T.size();
    if (TN < 16) { std::cerr << "Stream too short: " << TN << "\n"; return 2; }

    // Build 5-gram bitset & chained hash index (both fwd & atbash in bitset, fwd/atbash lookup via head)
    std::vector<uint8_t> bits(P5 / 8 + 1, 0);
    std::vector<int32_t> head(P5, -1);
    std::vector<int32_t> nxt(TN, -1);
    for (int i = TN - 5; i >= 0; i--) {
        uint32_t c = code5(&T[i]);
        bits[c >> 3] |= (uint8_t)(1u << (c & 7u));
        nxt[i] = head[c];
        head[c] = i;
        int a[5];
        for (int j = 0; j < 5; j++) a[j] = 28 - T[i + j];
        uint32_t ca = code5(a);
        bits[ca >> 3] |= (uint8_t)(1u << (ca & 7u));
    }

    uint32_t MTBASE[624];
    MTBASE[0] = 19650218u;
    for (int i = 1; i < 624; i++) MTBASE[i] = 1812433253u * (MTBASE[i - 1] ^ (MTBASE[i - 1] >> 30)) + (uint32_t)i;

    // Load OpenCL kernel source (supports direct monolith path or split mt + lcg files)
    std::string cl_src;
    {
        std::ifstream fc(cl_path);
        if (fc) {
            std::ostringstream ss;
            ss << fc.rdbuf();
            cl_src = ss.str();
        } else {
            namespace fs = std::filesystem;
            fs::path p(cl_path);
            fs::path p_mt = p.parent_path() / "c12_kernels_mt.cl";
            fs::path p_lcg = p.parent_path() / "c12_kernels_lcg.cl";
            std::ifstream f_mt(p_mt), f_lcg(p_lcg);
            if (!f_mt || !f_lcg) {
                std::cerr << "Cannot open kernel file(s): " << cl_path << " or split mt/lcg files\n";
                return 2;
            }
            std::ostringstream ss;
            ss << f_mt.rdbuf() << "\n" << f_lcg.rdbuf();
            cl_src = ss.str();
        }
    }

    OpenCLAPI cl;
    if (!cl.load()) {
        std::cerr << "Failed to load OpenCL library (OpenCL.dll / libOpenCL.so.1)\n";
        return 2;
    }

    cl_uint num_plat = 0;
    if (cl.clGetPlatformIDs(0, nullptr, &num_plat) != CL_SUCCESS || num_plat == 0) {
        std::cerr << "No OpenCL platform found\n";
        return 2;
    }
    std::vector<cl_platform_id> plats(num_plat);
    cl.clGetPlatformIDs(num_plat, plats.data(), nullptr);

    cl_device_id dev = nullptr;
    std::string dev_name = "unknown";
    cl_uint compute_units = 0;
    for (auto p : plats) {
        cl_uint nd = 0;
        if (cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
            std::vector<cl_device_id> devs(nd);
            cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
            dev = devs[0];
            char buf[256] = {0};
            cl.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
            cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, nullptr);
            dev_name = buf;
            if (dev_name.find("NVIDIA") != std::string::npos || dev_name.find("RTX") != std::string::npos) break;
        }
    }
    if (!dev) {
        std::cerr << "No GPU OpenCL device found\n";
        return 2;
    }
    std::printf("[GPU] Device: %s (CUs=%u) | Stream=%d runes | Kernel=%s | Seeds=[%llu, %llu)\n",
                dev_name.c_str(), compute_units, TN, kernel_name.c_str(),
                (unsigned long long)seed_lo, (unsigned long long)seed_hi);
    std::fflush(stdout);

    cl_int err = 0;
    cl_context ctx = cl.clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    cl_command_queue q = cl.clCreateCommandQueue(ctx, dev, 0, &err);

    const char *src_ptr = cl_src.c_str();
    size_t src_len = cl_src.size();
    cl_program prog = cl.clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
    err = cl.clBuildProgram(prog, 1, &dev, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string blog(log_sz + 1, '\0');
        cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, &blog[0], nullptr);
        std::cerr << "OpenCL build failed (" << err << "):\n" << blog << "\n";
        return 2;
    }

    cl_kernel krn = cl.clCreateKernel(prog, kernel_name.c_str(), &err);
    if (err != CL_SUCCESS || !krn) {
        std::cerr << "Failed to create kernel " << kernel_name << " (" << err << ")\n";
        return 2;
    }

    cl_mem d_bits = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bits.size(), bits.data(), &err);
    cl_mem d_head = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, head.size() * sizeof(int32_t), head.data(), &err);
    cl_mem d_nxt  = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nxt.size() * sizeof(int32_t), nxt.data(), &err);
    cl_mem d_T    = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, T.size() * sizeof(int32_t), T.data(), &err);
    cl_mem d_mtbase = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(MTBASE), MTBASE, &err);

    int32_t h_hit_count = 0;
    int32_t h_max_run = 0;
    uint32_t h_prefilter_chunk = 0;
    std::vector<HitRecord> h_hits(MAX_HITS);

    cl_mem d_hit_count = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int32_t), &h_hit_count, &err);
    cl_mem d_max_run   = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int32_t), &h_max_run, &err);
    cl_mem d_pref      = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(uint32_t), &h_prefilter_chunk, &err);
    cl_mem d_hits      = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, MAX_HITS * sizeof(HitRecord), nullptr, &err);

    bool needs_mtbase = (kernel_name == "kernel_cpython3");
    int max_hits_arg = MAX_HITS;

    uint64_t chunk_size = 1ULL << chunk_pow2;
    uint64_t total_prefilter = 0;
    auto t0 = std::chrono::steady_clock::now();
    auto t_last_print = t0;

    for (uint64_t cur = seed_lo; cur < seed_hi; cur += chunk_size) {
        uint64_t cnt = (seed_hi - cur < chunk_size) ? (seed_hi - cur) : chunk_size;
        h_prefilter_chunk = 0;
        cl.clEnqueueWriteBuffer(q, d_pref, CL_TRUE, 0, sizeof(uint32_t), &h_prefilter_chunk, 0, nullptr, nullptr);

        cl_uint ai = 0;
        cl.clSetKernelArg(krn, ai++, sizeof(uint64_t), &cur);
        cl.clSetKernelArg(krn, ai++, sizeof(uint64_t), &cnt);
        if (needs_mtbase) cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_mtbase);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_bits);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_head);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_nxt);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_T);
        cl.clSetKernelArg(krn, ai++, sizeof(int32_t), &TN);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_hit_count);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_max_run);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_pref);
        cl.clSetKernelArg(krn, ai++, sizeof(cl_mem), &d_hits);
        cl.clSetKernelArg(krn, ai++, sizeof(int32_t), &max_hits_arg);

        size_t lws = 256;
        size_t gws = ((size_t)cnt + lws - 1) / lws * lws;
        err = cl.clEnqueueNDRangeKernel(q, krn, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "clEnqueueNDRangeKernel failed: " << err << "\n";
            return 2;
        }
        cl.clFinish(q);

        cl.clEnqueueReadBuffer(q, d_pref, CL_TRUE, 0, sizeof(uint32_t), &h_prefilter_chunk, 0, nullptr, nullptr);
        total_prefilter += (uint64_t)h_prefilter_chunk;

        auto now = std::chrono::steady_clock::now();
        double dt_print = std::chrono::duration<double>(now - t_last_print).count();
        if (dt_print >= 5.0 || cur + cnt >= seed_hi) {
            cl.clEnqueueReadBuffer(q, d_hit_count, CL_TRUE, 0, sizeof(int32_t), &h_hit_count, 0, nullptr, nullptr);
            cl.clEnqueueReadBuffer(q, d_max_run, CL_TRUE, 0, sizeof(int32_t), &h_max_run, 0, nullptr, nullptr);
            double elapsed = std::chrono::duration<double>(now - t0).count();
            uint64_t done = (cur + cnt) - seed_lo;
            double pct = 100.0 * (double)done / (double)(seed_hi - seed_lo);
            double mseeds = (double)done / (elapsed > 1e-6 ? elapsed * 1e6 : 1.0);
            std::printf("  [%.1f%%] seeds=%llu / %llu | %.2f MSeeds/s | elapsed=%.2fs | max_run=%d | logged(>=10)=%d | prefilter=%llu\n",
                        pct, (unsigned long long)done, (unsigned long long)(seed_hi - seed_lo),
                        mseeds, elapsed, h_max_run, h_hit_count, (unsigned long long)total_prefilter);
            std::fflush(stdout);
            t_last_print = now;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t0).count();
    cl.clEnqueueReadBuffer(q, d_hit_count, CL_TRUE, 0, sizeof(int32_t), &h_hit_count, 0, nullptr, nullptr);
    cl.clEnqueueReadBuffer(q, d_max_run, CL_TRUE, 0, sizeof(int32_t), &h_max_run, 0, nullptr, nullptr);
    int read_n = (h_hit_count < MAX_HITS) ? h_hit_count : MAX_HITS;
    if (read_n > 0) {
        cl.clEnqueueReadBuffer(q, d_hits, CL_TRUE, 0, read_n * sizeof(HitRecord), h_hits.data(), 0, nullptr, nullptr);
    }

    int hits_ge14 = 0;
    HitRecord best_rec = {0, 0, -1, 0};
    int best_rec_run = 0;
    for (int i = 0; i < read_n; i++) {
        const auto &rec = h_hits[i];
        int m = rec.packed_meta & 0xFF;
        int red = (rec.packed_meta >> 8) & 0xF;
        int direct = (rec.packed_meta >> 12) & 1;
        int atb = (rec.packed_meta >> 13) & 1;
        int subgen = (rec.packed_meta >> 14) & 0xF;
        int rlen = (rec.packed_meta >> 18) & 0xFF;
        if (rlen >= 14) hits_ge14++;
        if (rlen > best_rec_run) { best_rec_run = rlen; best_rec = rec; }
        if (rlen >= 11) {
            std::printf("  [%s] kernel=%s subgen=%d seed=%u m=%d red=%d direct=%d atbash=%d pos=%d run=%d emitted=%d\n",
                        (rlen >= 14 ? "HIT" : "NEAR"), kernel_name.c_str(), subgen, rec.seed,
                        m, red, direct, atb, rec.pos, rlen, rec.emitted_len);
        }
    }

    std::printf("DONE kernel=%s seeds=[%llu,%llu) elapsed=%.3fs MSeeds_per_sec=%.2f prefilter=%llu logged_ge10=%d hits_ge14=%d max_run=%d\n",
                kernel_name.c_str(), (unsigned long long)seed_lo, (unsigned long long)seed_hi,
                total_sec, (double)(seed_hi - seed_lo) / (total_sec > 1e-6 ? total_sec * 1e6 : 1.0),
                (unsigned long long)total_prefilter, h_hit_count, hits_ge14, h_max_run);

    if (!json_out.empty()) {
        std::ofstream fj(json_out);
        fj << "{\n"
           << "  \"kernel\": \"" << kernel_name << "\",\n"
           << "  \"device\": \"" << dev_name << "\",\n"
           << "  \"compute_units\": " << compute_units << ",\n"
           << "  \"seed_lo\": " << seed_lo << ",\n"
           << "  \"seed_hi\": " << seed_hi << ",\n"
           << "  \"seeds_swept\": " << (seed_hi - seed_lo) << ",\n"
           << "  \"elapsed_sec\": " << total_sec << ",\n"
           << "  \"mseeds_per_sec\": " << ((double)(seed_hi - seed_lo) / (total_sec > 1e-6 ? total_sec * 1e6 : 1.0)) << ",\n"
           << "  \"prefilter_5gram_hits\": " << total_prefilter << ",\n"
           << "  \"near_hits_ge10\": " << h_hit_count << ",\n"
           << "  \"hits_ge14\": " << hits_ge14 << ",\n"
           << "  \"max_run\": " << h_max_run << ",\n";
        if (best_rec_run > 0) {
            fj << "  \"best_record\": {\n"
               << "    \"seed\": " << best_rec.seed << ",\n"
               << "    \"subgen\": " << ((best_rec.packed_meta >> 14) & 0xF) << ",\n"
               << "    \"m\": " << (best_rec.packed_meta & 0xFF) << ",\n"
               << "    \"red\": " << ((best_rec.packed_meta >> 8) & 0xF) << ",\n"
               << "    \"direct\": " << ((best_rec.packed_meta >> 12) & 1) << ",\n"
               << "    \"atbash\": " << ((best_rec.packed_meta >> 13) & 1) << ",\n"
               << "    \"pos\": " << best_rec.pos << ",\n"
               << "    \"run_len\": " << best_rec_run << "\n"
               << "  },\n";
        }
        fj << "  \"notable_records_ge11\": [\n";
        bool first = true;
        for (int i = 0; i < read_n; i++) {
            const auto &rec = h_hits[i];
            int rlen = (rec.packed_meta >> 18) & 0xFF;
            if (rlen < 11) continue;
            if (!first) fj << ",\n";
            first = false;
            fj << "    {\"seed\": " << rec.seed
               << ", \"subgen\": " << ((rec.packed_meta >> 14) & 0xF)
               << ", \"m\": " << (rec.packed_meta & 0xFF)
               << ", \"red\": " << ((rec.packed_meta >> 8) & 0xF)
               << ", \"direct\": " << ((rec.packed_meta >> 12) & 1)
               << ", \"atbash\": " << ((rec.packed_meta >> 13) & 1)
               << ", \"pos\": " << rec.pos
               << ", \"run_len\": " << rlen << "}";
        }
        fj << "\n  ]\n}\n";
    }

    cl.clReleaseMemObject(d_bits);
    cl.clReleaseMemObject(d_head);
    cl.clReleaseMemObject(d_nxt);
    cl.clReleaseMemObject(d_T);
    cl.clReleaseMemObject(d_mtbase);
    cl.clReleaseMemObject(d_hit_count);
    cl.clReleaseMemObject(d_max_run);
    cl.clReleaseMemObject(d_pref);
    cl.clReleaseMemObject(d_hits);
    cl.clReleaseKernel(krn);
    cl.clReleaseProgram(prog);
    cl.clReleaseCommandQueue(q);
    cl.clReleaseContext(ctx);
    return 0;
}
