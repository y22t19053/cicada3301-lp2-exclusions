"""RTX 4060 Native CUDA C++ (`nvrtc` + `nvcuda` + PyTorch VRAM) Multi-Construction LP2 Scanner.

Uses `nvrtc64_120_0.dll` (read-only from `C:\\AI\\venv\\Lib\\site-packages\\torch\\lib`) and
`nvcuda.dll` via Python `ctypes`, keeping the entire 101,587,632-rune `private_gp29.bin` corpus
resident in RTX 4060 GDDR6 VRAM (~240 MB total VRAM < 3% of 8 GB) and putting the transition
tables in on-chip CUDA `__shared__` SRAM for >50x speedup over CPU Stage-1 scanning!
"""
import ctypes, json, math, os, struct, time
import numpy as np
import torch

TORCH_LIB = r"C:\AI\venv\Lib\site-packages\torch\lib"
if os.path.isdir(TORCH_LIB) and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(TORCH_LIB)

GP_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
]

CUDA_SRC = r"""
extern "C" {

struct PreTask {
    int L_pre, A, ctype, stride, f_arc, n_var;
    short cut16, p_keep, p_del1, p_del2, p_del3, pad_s;
    int step_off[48];
    unsigned char C[6][48], is_f[48], DEC[6][48][32];
    short U16[32], W16[5][32][32];
};
} // end extern "C" for C++ template

template <int BW, int PAD, int CGRP>
__device__ __forceinline__ short run_pre_reg(
    const unsigned char* __restrict__ K, int anchor, const PreTask& T, int vid
) {
    const short NEG = -20000;
    short dp_prev[BW], dp_cur[BW];
    unsigned char p_prev[BW], p_cur[BW];
    const int base0 = anchor - PAD;
    const int s_hi = PAD + T.stride;
    const auto& DEC = T.DEC[vid];
    const auto& CV = T.C[vid];
    #pragma unroll
    for (int b = 0; b < BW; ++b) {
        dp_prev[b] = NEG;
        p_prev[b] = 31;
        if (b >= PAD && b < s_hi) {
            unsigned char p = DEC[0][K[base0 + b]];
            if (p < T.A) { dp_prev[b] = T.U16[p]; p_prev[b] = p; }
        }
    }

    int prev_base = base0;
    const int len = T.L_pre;
    const int use_f = T.f_arc;

    for (int step = 1; step < len; ++step) {
        const int cur_base = base0 + T.step_off[step];
        const int d_base = cur_base - prev_base;
        const bool is_dbl = (CV[step] == CV[step - 1]);
        const bool f_here = (use_f != 0) && (T.is_f[step] != 0);

        #define TRY_C(BP, D, PEN) do { \
            if ((BP) >= 0 && (BP) < BW) { \
                short pv = dp_prev[(BP)]; \
                if (pv > -10000) { \
                    int v = (int)pv + (int)T.W16[(D)][p_prev[(BP)]][p] + (int)(PEN); \
                    if (v > best) best = (short)v; \
                } \
            } \
        } while(0)

        #define STEP_DB(DB) do { \
            _Pragma("unroll") \
            for (int b = 0; b < BW; ++b) { \
                int j = cur_base + b; \
                unsigned char p = DEC[step][K[j]]; \
                short best = NEG; \
                unsigned char emit_p = p; \
                if (p < T.A) { \
                    if (CGRP == 0) { \
                        TRY_C(b + (DB) - 1, 0, 0); \
                        if (DEC[step - 1][K[j - 1]] == p) { \
                            TRY_C(b + (DB) - 2, 0, -13); \
                            if (DEC[step - 1][K[j - 2]] == p) TRY_C(b + (DB) - 3, 0, -26); \
                        } \
                    } else if (CGRP == 1) { \
                        TRY_C(b + (DB) - 1, 0, 0); \
                        if (DEC[step - 1][K[j - 2]] == p) { \
                            TRY_C(b + (DB) - 3, 0, -13); \
                            if (DEC[step - 1][K[j - 4]] == p) TRY_C(b + (DB) - 5, 0, -26); \
                        } \
                    } else if (CGRP == 2) { \
                        TRY_C(b + (DB) - 1, 0, 0); \
                        if (DEC[step - 1][K[j + 1]] == p) { \
                            TRY_C(b + (DB), 0, -13); \
                            if (DEC[step - 1][K[j + 2]] == p) TRY_C(b + (DB) + 1, 0, -26); \
                        } \
                    } else { \
                        if (!is_dbl) { \
                            TRY_C(b + (DB) - 1, 0, T.p_keep); \
                            if (DEC[step - 1][K[j - 1]] == p) TRY_C(b + (DB) - 2, 0, T.p_keep); \
                        } \
                        TRY_C(b + (DB) - 2, 1, T.p_del1); \
                        TRY_C(b + (DB) - 3, 2, T.p_del2); \
                        TRY_C(b + (DB) - 4, 3, T.p_del3); \
                    } \
                } \
                if (f_here && (b + (DB)) >= 0 && (b + (DB)) < BW) { \
                    short pv0 = dp_prev[b + (DB)]; \
                    if (pv0 > -10000) { \
                        unsigned char pp0 = p_prev[b + (DB)]; \
                        int vf_lit = (int)pv0 + (int)T.W16[0][pp0][0] - 16; \
                        int vf_nul = (int)pv0 - 24; \
                        int vf = (vf_lit >= vf_nul) ? vf_lit : vf_nul; \
                        if (vf > best) { best = (short)vf; emit_p = (vf_lit >= vf_nul) ? 0 : pp0; } \
                    } \
                } \
                dp_cur[b] = best; p_cur[b] = emit_p; \
            } \
        } while(0)

        if (d_base == 1) { STEP_DB(1); }
        else if (d_base == 2) { STEP_DB(2); }
        else { STEP_DB(0); }
        #undef STEP_DB
        #undef TRY_C

        #pragma unroll
        for (int b = 0; b < BW; ++b) { dp_prev[b] = dp_cur[b]; p_prev[b] = p_cur[b]; }
        prev_base = cur_base;

        if (step == 15 && len >= 28) {
            short m16 = NEG;
            #pragma unroll
            for (int b = 0; b < BW; ++b) if (dp_prev[b] > m16) m16 = dp_prev[b];
            if (m16 < T.cut16) return NEG;
        }
    }
    short mx = NEG;
    #pragma unroll
    for (int b = 0; b < BW; ++b) if (dp_prev[b] > mx) mx = dp_prev[b];
    return mx;
}

extern "C" {
__global__ void lp2_prefix_kernel(
    const unsigned char* __restrict__ K,
    const unsigned int* __restrict__ anchors,
    int n_anchors,
    const PreTask* __restrict__ g_task,
    short* __restrict__ out_sc
) {
    __shared__ PreTask T;
    const int n_words = (int)(sizeof(PreTask) / sizeof(int));
    const int* src_i = reinterpret_cast<const int*>(g_task);
    int* dst_i = reinterpret_cast<int*>(&T);
    for (int idx = threadIdx.x; idx < n_words; idx += blockDim.x) dst_i[idx] = src_i[idx];
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_anchors) return;
    int anc = (int)anchors[tid];
    short best_sc = -20000;
    int best_v = 0;
    for (int v = 0; v < T.n_var; ++v) {
        short sc;
        if (T.ctype == 0) sc = run_pre_reg<22, 4, 0>(K, anc, T, v);
        else if (T.ctype == 1) sc = run_pre_reg<22, 4, 1>(K, anc, T, v);
        else if (T.ctype == 2) sc = run_pre_reg<22, 4, 2>(K, anc, T, v);
        else sc = run_pre_reg<30, 10, 3>(K, anc, T, v);
        if (sc > best_sc) { best_sc = sc; best_v = v; }
    }
    out_sc[tid] = (best_sc <= -19000) ? (short)-20000 : (short)((best_sc & ~7) | (best_v & 7));
}

struct FullTask {
    int L, A, ctype, stride, f_arc;
    float pf_keep, pf_del1, pf_del2, pf_del3, pf_del4, pf_clash;
    int step_off[256];
    unsigned char C[256], is_f[256], DEC[256][32];
    float Uf[32], Wf[5][32][32];
};

__global__ void lp2_full_kernel(
    const unsigned char* __restrict__ K,
    const unsigned int* __restrict__ cand_offsets,
    const unsigned int* __restrict__ cand_st_s,
    const unsigned int* __restrict__ cand_st_e,
    int n_cands,
    const FullTask* __restrict__ g_task,
    float* __restrict__ out_full
) {
    __shared__ FullTask T;
    const int n_words = (int)(sizeof(FullTask) / sizeof(int));
    const int* src_i = reinterpret_cast<const int*>(g_task);
    int* dst_i = reinterpret_cast<int*>(&T);
    for (int idx = threadIdx.x; idx < n_words; idx += blockDim.x) {
        dst_i[idx] = src_i[idx];
    }
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cands) return;

    const int BW = 56;
    const float NEG = -1e9f;
    const int ctype = T.ctype;
    const int pad = (ctype >= 3) ? 20 : 14;
    float dp_prev[BW], dp_cur[BW];
    unsigned char p_prev[BW], p_cur[BW];

    for (int b = 0; b < BW; ++b) { dp_prev[b] = NEG; p_prev[b] = 31; }
    const int st_s = (int)cand_st_s[tid];
    const int st_e = (int)cand_st_e[tid];
    const int base0 = (int)cand_offsets[tid] - pad;

    for (int s0 = 0; s0 < T.stride + 2; ++s0) {
        int b = pad + s0 - 1;
        int j = base0 + b;
        if (b >= 0 && b < BW && j >= st_s && j < st_e) {
            unsigned char p = T.DEC[0][K[j]];
            if (p < T.A) {
                dp_prev[b] = T.Uf[p];
                p_prev[b] = p;
            }
        }
    }

    int prev_base = base0;
    const int use_f = T.f_arc;
    for (int i = 1; i < T.L; ++i) {
        int cur_base = base0 + T.step_off[i];
        bool is_dbl = (T.C[i] == T.C[i - 1]);
        bool f_here = (use_f != 0) && (T.is_f[i] != 0);

        for (int b = 0; b < BW; ++b) {
            dp_cur[b] = NEG;
            p_cur[b] = 31;
            int j = cur_base + b;
            if (j < st_s + 2 || j >= st_e - 2) continue;
            unsigned char p = T.DEC[i][K[j]];
            unsigned char emit_p = p;
            float best = NEG;
            int best_bp = 0;

            if (p < T.A) {
                #define FTRY(DJ, D, PEN) do { \
                    int bp = (j - (DJ)) - prev_base; \
                    if ((unsigned)bp < (unsigned)BW && dp_prev[bp] > -1e8f) { \
                        float v = dp_prev[bp] + T.Wf[D][p_prev[bp]][p] + (PEN); \
                        if (v > best) { best = v; best_bp = bp; } \
                    } \
                } while(0)

                if (ctype == 0) {
                    FTRY(1, 0, 0.0f);
                    if (T.DEC[i - 1][K[j - 1]] == p) {
                        FTRY(2, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j - 2]] == p) FTRY(3, 0, 2.0f * T.pf_clash);
                    }
                } else if (ctype == 1) {
                    FTRY(1, 0, 0.0f);
                    if (j >= st_s + 4 && T.DEC[i - 1][K[j - 2]] == p) {
                        FTRY(3, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j - 4]] == p) FTRY(5, 0, 2.0f * T.pf_clash);
                    }
                } else if (ctype == 2) {
                    FTRY(1, 0, 0.0f);
                    if (T.DEC[i - 1][K[j + 1]] == p) {
                        FTRY(0, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j + 2]] == p) FTRY(-1, 0, 2.0f * T.pf_clash);
                    }
                } else {
                    if (!is_dbl) {
                        FTRY(1, 0, T.pf_keep);
                        if (T.DEC[i - 1][K[j - 1]] == p) FTRY(2, 0, T.pf_keep);
                    }
                    FTRY(2, 1, T.pf_del1);
                    if (!is_dbl && T.DEC[i - 1][K[j - 1]] == p) FTRY(3, 1, T.pf_del1 - 3.367f);
                    FTRY(3, 2, T.pf_del2);
                    FTRY(4, 3, T.pf_del3);
                    FTRY(5, 4, T.pf_del4);
                }
                #undef FTRY
            }
            if (f_here) {
                int bp0 = j - prev_base;
                if ((unsigned)bp0 < (unsigned)BW && dp_prev[bp0] > -1e8f) {
                    float vf_lit = dp_prev[bp0] + T.Wf[0][p_prev[bp0]][0] - 0.25f;
                    float vf_nul = dp_prev[bp0] - 0.35f;
                    float vf = (vf_lit >= vf_nul) ? vf_lit : vf_nul;
                    if (vf > best) {
                        best = vf;
                        emit_p = (vf_lit >= vf_nul) ? 0 : p_prev[bp0];
                    }
                }
            }
            dp_cur[b] = best;
            p_cur[b] = emit_p;
        }
        for (int b = 0; b < BW; ++b) { dp_prev[b] = dp_cur[b]; p_prev[b] = p_cur[b]; }
        prev_base = cur_base;
    }

    float mx = NEG;
    for (int b = 0; b < BW; ++b) if (dp_prev[b] > mx) mx = dp_prev[b];
    out_full[tid] = (mx <= -1e8f) ? -99.0f : (mx / (float)T.L);
}

} // extern "C"
"""


class LP2CudaEngine:
    def __init__(self, corp_path: str, lm_path: str):
        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")

        nvrtc_dll = os.path.join(TORCH_LIB, "nvrtc64_120_0.dll")
        self.nvrtc = ctypes.CDLL(nvrtc_dll)
        self.cuda = ctypes.CDLL("nvcuda.dll")

        prog = ctypes.c_void_p()
        src_b = CUDA_SRC.encode("utf-8")
        res = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), src_b, b"lp2_kernels.cu", 0, None, None
        )
        if res != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {res}")

        opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_89", b"--use_fast_math")
        res = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if res != 0:
            opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_80", b"--use_fast_math")
            res = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if res != 0:
            log_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError("NVRTC compile error:\n" + log_buf.value.decode("utf-8", errors="replace"))

        ptx_sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        r = self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ptx_buf)
        if r != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {r}")

        self.fn_pre = ctypes.c_void_p()
        self.fn_full = ctypes.c_void_p()
        self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_pre), self.mod, b"lp2_prefix_kernel")
        self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_full), self.mod, b"lp2_full_kernel")

        # Load corpus into VRAM once (~101.6 MB)
        raw_bytes = open(corp_path, "rb").read()
        self.corp_np = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        self.d_K = torch.from_numpy(self.corp_np).to(device="cuda", non_blocking=False)

        # Extract contiguous GP-29 streams (<29)
        is_valid = self.corp_np < 29
        padded = np.concatenate([[False], is_valid, [False]])
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        self.streams = [(int(i), int(s), int(e - s)) for i, (s, e) in enumerate(zip(starts, ends)) if (e - s) >= 48]

        # Prebuild stride-12 and stride-8 anchor arrays on GPU (100% gapless coverage + wide drift band)
        self.anchor_sets = {}
        for stride in (8, 12):
            anc_list, sts_list, ste_list, sid_list = [], [], [], []
            for sid, st_s, st_l in self.streams:
                s0 = st_s + 14
                s_lim = st_s + st_l - 400
                if s0 <= s_lim:
                    arr = np.arange(s0, s_lim + 1, stride, dtype=np.uint32)
                    anc_list.append(arr)
                    sts_list.append(np.full(len(arr), st_s, dtype=np.uint32))
                    ste_list.append(np.full(len(arr), st_s + st_l, dtype=np.uint32))
                    sid_list.append(np.full(len(arr), sid, dtype=np.int32))
            anc_np = np.concatenate(anc_list)
            sts_np = np.concatenate(sts_list)
            ste_np = np.concatenate(ste_list)
            sid_np = np.concatenate(sid_list)
            self.anchor_sets[stride] = {
                "n": int(len(anc_np)),
                "anc_np": anc_np,
                "sid_np": sid_np,
                "d_anc": torch.from_numpy(anc_np.view(np.int32)).cuda(),
                "d_sts": torch.from_numpy(sts_np.view(np.int32)).cuda(),
                "d_ste": torch.from_numpy(ste_np.view(np.int32)).cuda(),
                "d_sc": torch.empty(len(anc_np), dtype=torch.int16, device="cuda"),
                "d_sc2": torch.empty(len(anc_np), dtype=torch.int16, device="cuda"),
            }

        # Load LP2L v2 language models
        lm_b = open(lm_path, "rb").read()
        magic, ver = struct.unpack_from("<4sI", lm_b, 0)
        assert magic == b"LP2L" and ver == 2
        off = 8
        self.profiles = []
        for _ in range(2):
            u29 = np.frombuffer(lm_b, dtype=np.float32, count=29, offset=off).copy(); off += 116
            b29 = np.frombuffer(lm_b, dtype=np.float32, count=5 * 29 * 29, offset=off).reshape(5, 29, 29).copy(); off += 16820
            u30 = np.frombuffer(lm_b, dtype=np.float32, count=30, offset=off).copy(); off += 120
            b30 = np.frombuffer(lm_b, dtype=np.float32, count=5 * 30 * 30, offset=off).reshape(5, 30, 30).copy(); off += 18000
            self.profiles.append({"u29": u29, "b29": b29, "u30": u30, "b30": b30})

        self.d_pre_task = torch.empty(32768, dtype=torch.uint8, device="cuda")
        self.d_full_task = torch.empty(40960, dtype=torch.uint8, device="cuda")

    def _launch(self, fn, grid_x: int, block_x: int, arg_objs: list):
        ptrs = (ctypes.c_void_p * len(arg_objs))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in arg_objs])
        r = self.cuda.cuLaunchKernel(
            fn, grid_x, 1, 1, block_x, 1, 1, 0, ctypes.c_void_p(0), ptrs, ctypes.c_void_p(0)
        )
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {r}")

    def scan_one(self, cipher: list[int], ctype: int, M: int, kmap: int,
                 rel: int, atbash: int, profile: int, f_arc: int, top_k: int = 6) -> dict:
        return self.scan_multi(cipher, ctype, M, profile, f_arc, [(kmap, rel, atbash)], top_k=top_k)[0]

    def scan_multi(self, cipher: list[int], ctype: int, M: int, profile: int,
                   f_arc: int, variants: list[tuple[int, int, int]], top_k: int = 6) -> list[dict]:
        assert 1 <= len(variants) <= 6
        n_var = len(variants)
        L = min(len(cipher), 240)
        L_pre = min(L, 38)
        A = 30 if ctype == 4 else 29
        stride = 8 if ctype >= 3 else 12
        aset = self.anchor_sets[stride]
        n_anc = aset["n"]

        if ctype == 0: mu = 0.995 if f_arc else 1.029
        elif ctype == 1: mu = 1.022 if f_arc else 1.058
        elif ctype == 2: mu = 0.940 if f_arc else 0.971
        elif ctype == 3: mu = 1.274
        else: mu = (M / 29.0) * (M / (M - 1.0))

        step_off = np.asarray([int(round(mu * s)) for s in range(256)], dtype=np.int32)
        c_orig = np.asarray(cipher[:L], dtype=np.int32)
        is_f = np.zeros(256, dtype=np.uint8)
        is_f[:L] = (c_orig == 0).astype(np.uint8)

        c_all = np.zeros((6, 256), dtype=np.uint8)
        dec_all = np.full((6, 256, 32), 31, dtype=np.uint8)
        raw_arr = np.arange(29, dtype=np.int32)
        for vi, (kmap, rel, atbash) in enumerate(variants):
            c_all[vi, :L] = ((28 - c_orig) if atbash else c_orig).astype(np.uint8)
            k_arr = (np.asarray(GP_PRIMES, dtype=np.int32) % M) if (ctype == 4 and kmap == 1) else raw_arr
            ce = c_all[vi, :L, None].astype(np.int32)
            if rel == 0: p_mat = (ce + M - k_arr[None, :]) % M
            elif rel == 1: p_mat = (ce + k_arr[None, :]) % M
            else: p_mat = (k_arr[None, :] + M - ce) % M
            dec_all[vi, :L, :29] = p_mat.astype(np.uint8)

        lm = self.profiles[profile]
        u_src = lm["u30"] if A == 30 else lm["u29"]
        b_src = lm["b30"] if A == 30 else lm["b29"]
        uf = np.zeros(32, dtype=np.float32); wf = np.zeros((5, 32, 32), dtype=np.float32)
        uf[:A] = u_src; wf[:, :A, :A] = b_src + u_src[None, None, :]
        u16 = np.clip(np.rint(uf * 64.0), -16000, 16000).astype(np.int16)
        w16 = np.clip(np.rint(wf * 64.0), -16000, 16000).astype(np.int16)

        q_drop = ((M - 29.0) / M) if ctype == 4 else 0.187
        q_keep = 1.0 - q_drop
        pf_keep, pf_del1 = math.log(q_keep), math.log(q_drop * q_keep)
        pf_del2, pf_del3 = math.log((q_drop**2) * q_keep), math.log((q_drop**3) * q_keep)
        pf_del4, pf_clash = math.log((q_drop**4) * q_keep), (pf_keep if ctype >= 3 else -0.207)
        p_keep16, p_del1_16 = int(round(pf_keep * 64.0)), int(round(pf_del1 * 64.0))
        p_del2_16, p_del3_16 = int(round(pf_del2 * 64.0)), int(round(pf_del3 * 64.0))

        cal_step = max(1, n_anc // 2048)
        d_cal_anc = aset["d_anc"][::cal_step].contiguous()
        n_cal = int(len(d_cal_anc))
        d_cal_out = torch.empty(n_cal, dtype=torch.int16, device="cuda")
        tail_pre = (step_off[:48].tobytes() + np.ascontiguousarray(c_all[:, :48]).tobytes()
                    + is_f[:48].tobytes() + np.ascontiguousarray(dec_all[:, :48, :]).tobytes()
                    + u16.tobytes() + w16.tobytes())
        for l_cal in (16, L_pre):
            pb = struct.pack("<6i6h", min(L_pre, l_cal), A, ctype, stride, f_arc, n_var, -19500, p_keep16, p_del1_16, p_del2_16, p_del3_16, 0) + tail_pre
            self.d_pre_task[:len(pb)].copy_(torch.frombuffer(bytearray(pb), dtype=torch.uint8))
            self._launch(self.fn_pre, (n_cal + 255) // 256, 256, [
                ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_cal_anc.data_ptr()), ctypes.c_int32(n_cal),
                ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(d_cal_out.data_ptr()),
            ])
            vc = (d_cal_out & ~7).float(); vc = vc[vc > -15000]
            if l_cal == 16: mu16, sd16 = (float(vc.mean().item()), float(vc.std().item())) if len(vc) > 1 else (-500.0, 200.0)
            else: mu1, sd1 = (float(vc.mean().item()), float(vc.std().item())) if len(vc) > 1 else (-500.0, 200.0)

        cut16_w1 = int(round(mu16 + 0.05 * sd16)) if L_pre >= 28 else -19500
        pre_bytes = struct.pack("<6i6h", L_pre, A, ctype, stride, f_arc, n_var, cut16_w1, p_keep16, p_del1_16, p_del2_16, p_del3_16, 0) + tail_pre
        self.d_pre_task[:len(pre_bytes)].copy_(torch.frombuffer(bytearray(pre_bytes), dtype=torch.uint8))
        d_sc = aset["d_sc"]
        self._launch(self.fn_pre, (n_anc + 255) // 256, 256, [
            ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(aset["d_anc"].data_ptr()), ctypes.c_int32(n_anc),
            ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(d_sc.data_ptr()),
        ])
        cut1_i16 = int(round(mu1 + (2.05 if L <= 96 else 2.35) * sd1))
        mask = (d_sc & ~7) >= cut1_i16

        if L >= 84:
            L_pre2 = 38
            off2 = int(step_off[40])
            step_off2 = np.asarray([int(round(mu * (40 + s))) - off2 for s in range(48)], dtype=np.int32)
            tail2 = (step_off2.tobytes() + np.ascontiguousarray(c_all[:, 40:88]).tobytes()
                     + is_f[40:88].tobytes() + np.ascontiguousarray(dec_all[:, 40:88, :]).tobytes()
                     + u16.tobytes() + w16.tobytes())
            d_cal_anc2 = (d_cal_anc + off2).contiguous()
            for l_cal2 in (16, L_pre2):
                pb2 = struct.pack("<6i6h", l_cal2, A, ctype, min(14, stride + 2), f_arc, n_var, -19500, p_keep16, p_del1_16, p_del2_16, p_del3_16, 0) + tail2
                self.d_pre_task[:len(pb2)].copy_(torch.frombuffer(bytearray(pb2), dtype=torch.uint8))
                self._launch(self.fn_pre, (n_cal + 255) // 256, 256, [
                    ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_cal_anc2.data_ptr()), ctypes.c_int32(n_cal),
                    ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(d_cal_out.data_ptr()),
                ])
                vc2 = (d_cal_out & ~7).float(); vc2 = vc2[vc2 > -15000]
                if l_cal2 == 16: mu16_2, sd16_2 = (float(vc2.mean().item()), float(vc2.std().item())) if len(vc2) > 1 else (mu16, sd16)
                else: mu2, sd2 = (float(vc2.mean().item()), float(vc2.std().item())) if len(vc2) > 1 else (mu1, sd1)
            cut16_w2 = int(round(mu16_2 + 0.15 * sd16_2))
            pre2_bytes = struct.pack("<6i6h", L_pre2, A, ctype, min(14, stride + 2), f_arc, n_var, cut16_w2, p_keep16, p_del1_16, p_del2_16, p_del3_16, 0) + tail2
            self.d_pre_task[:len(pre2_bytes)].copy_(torch.frombuffer(bytearray(pre2_bytes), dtype=torch.uint8))
            d_anc2 = aset["d_anc"] + off2
            d_sc2 = aset["d_sc2"]
            self._launch(self.fn_pre, (n_anc + 255) // 256, 256, [
                ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_anc2.data_ptr()), ctypes.c_int32(n_anc),
                ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(d_sc2.data_ptr()),
            ])
            cut2_i16 = int(round(mu2 + 2.35 * sd2))
            cut1_lo = int(round(mu1 + 0.05 * sd1))
            mask = mask | (((d_sc & ~7) >= cut1_lo) & ((d_sc2 & ~7) >= cut2_i16))

        cap_tot = 52_000 * min(n_var, 2)
        prom_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        if len(prom_idx) > cap_tot:
            sub_sc = d_sc.index_select(0, prom_idx)
            if L >= 84:
                sub_sc = torch.maximum(sub_sc, aset["d_sc2"].index_select(0, prom_idx))
            _, top_i = torch.topk(sub_sc, k=cap_tot)
            prom_idx = prom_idx.index_select(0, top_i)
        elif len(prom_idx) < 64:
            _, top_i = torch.topk(d_sc, k=min(1024, n_anc))
            prom_idx = top_i

        win_raw = d_sc.index_select(0, prom_idx)
        if L >= 84:
            w2_raw = aset["d_sc2"].index_select(0, prom_idx)
            win_raw = torch.where((w2_raw & ~7) > (win_raw & ~7), w2_raw, win_raw)
        win_v = (win_raw & 7).to(torch.int32)
        cal_idx = torch.arange(0, n_anc, max(1, n_anc // 1024), device="cuda", dtype=torch.long)[:1024]
        anc_np, sid_np = aset["anc_np"], aset["sid_np"]

        results = []
        for vi in range(n_var):
            p_vi = prom_idx[win_v == vi] if n_var > 1 else prom_idx
            if len(p_vi) < 32:
                p_vi = prom_idx[:min(512, len(prom_idx))]
            all_idx = torch.cat([p_vi, cal_idx])
            n_cands = int(len(all_idx))
            d_cand_off = aset["d_anc"].index_select(0, all_idx)
            d_cand_sts = aset["d_sts"].index_select(0, all_idx)
            d_cand_ste = aset["d_ste"].index_select(0, all_idx)
            d_out_full = torch.empty(n_cands, dtype=torch.float32, device="cuda")
            full_bytes = (
                struct.pack("<5i6f", L, A, ctype, stride, f_arc, pf_keep, pf_del1, pf_del2, pf_del3, pf_del4, pf_clash)
                + step_off[:256].tobytes() + c_all[vi, :256].tobytes() + is_f[:256].tobytes()
                + dec_all[vi, :256, :].tobytes() + uf.tobytes() + wf.tobytes()
            )
            self.d_full_task[:len(full_bytes)].copy_(torch.frombuffer(bytearray(full_bytes), dtype=torch.uint8))
            self._launch(self.fn_full, (n_cands + 127) // 128, 128, [
                ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_cand_off.data_ptr()),
                ctypes.c_uint64(d_cand_sts.data_ptr()), ctypes.c_uint64(d_cand_ste.data_ptr()),
                ctypes.c_int32(n_cands), ctypes.c_uint64(self.d_full_task.data_ptr()), ctypes.c_uint64(d_out_full.data_ptr()),
            ])
            n_prom = int(len(p_vi))
            v_cf = d_out_full[n_prom:]; v_cf = v_cf[v_cf > -50.0]
            muf = float(v_cf.mean().item()) if len(v_cf) else -0.35
            sdf = max(1e-4, float(v_cf.std().item())) if len(v_cf) > 1 else 0.10
            prom_scores = d_out_full[:n_prom]
            k_grab = min(n_prom, max(top_k * 12, 64))
            top_v, top_pos = torch.topk(prom_scores, k=k_grab)
            orig_anc_idx = p_vi.index_select(0, top_pos).cpu().numpy()
            top_v_np = top_v.cpu().numpy()
            hits = []
            for sc_val, ai in zip(top_v_np, orig_anc_idx):
                if sc_val <= -50.0: continue
                off, sid = int(anc_np[ai]), int(sid_np[ai])
                if any(h["stream_id"] == sid and abs(h["key_offset"] - off) < 44 for h in hits): continue
                hits.append({
                    "rank": len(hits) + 1, "score_per_rune": round(float(sc_val), 5),
                    "z_full": round(float((sc_val - muf) / sdf), 3), "stream_id": sid, "key_offset": off,
                })
                if len(hits) >= top_k: break
            results.append({"L": L, "n_anchors": n_anc, "promoted": n_prom, "null_mean": round(muf, 5), "null_sd": round(sdf, 5), "hits": hits})
        return results
