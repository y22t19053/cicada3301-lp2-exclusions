"""Stage 2 Wave 2A: RTX 4060 `nvrtc` CUDA Subsequence (V-DELETE p=0.187) & Modular V-SILENT (m=35..36, K in 0..35) Radar.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
Re-exports corpus builder helpers from `wave2a_corpus_builder`.
"""
import ctypes
import math
import os
import struct

import numpy as np
import torch

from wave2a_corpus_builder import (  # noqa: F401
    build_wave2a_corpora_and_profiles,
    chinese_to_wordcompound_pinyin_gp29_and_gp36,
    ensure_german_corpus,
    fold_german_or_latin_ascii,
    strip_gutenberg_boilerplate,
    text_to_gp29_and_gp36,
)

TORCH_LIB = r"C:\AI\venv\Lib\site-packages\torch\lib"
if os.path.isdir(TORCH_LIB) and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(TORCH_LIB)

WAVE2A_CUDA_SRC = r"""
extern "C" {
struct PreTask36 {
    int L_pre, A, ctype, stride, n_var, pad_i;
    short cut16, p_keep, p_del1, p_del2, p_del3, pad_s;
    int step_off[48];
    unsigned char C[6][48], DEC[6][48][40];
    short U16[32], W16[5][32][32];
};
}

template <int BW, int PAD>
__device__ __forceinline__ short run_pre36(
    const unsigned char* __restrict__ K, int anchor, const PreTask36& T, int vid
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
        dp_prev[b] = NEG; p_prev[b] = 31;
        if (b >= PAD && b < s_hi) {
            unsigned char kv = K[base0 + b];
            unsigned char p = (kv < 36) ? DEC[0][kv] : 31;
            if (p < T.A) { dp_prev[b] = T.U16[p]; p_prev[b] = p; }
        }
    }
    int prev_base = base0;
    for (int step = 1; step < T.L_pre; ++step) {
        const int cur_base = base0 + T.step_off[step];
        const int db = cur_base - prev_base;
        const bool is_dbl = (CV[step] == CV[step - 1]);

        #define TRY36(BP, D, PEN) do { \
            int _bp = (BP); \
            if (_bp >= 0 && _bp < BW) { \
                short pv = dp_prev[_bp]; \
                if (pv > -10000) { \
                    int v = (int)pv + (int)T.W16[(D)][p_prev[_bp]][p] + (int)(PEN); \
                    if (v > best) best = (short)v; \
                } \
            } \
        } while(0)

        for (int b = 0; b < BW; ++b) {
            int j = cur_base + b;
            unsigned char kv = K[j];
            unsigned char p = (kv < 36) ? DEC[step][kv] : 31;
            short best = NEG;
            if (p < T.A) {
                if (!is_dbl) {
                    TRY36(b + db - 1, 0, T.p_keep);
                    unsigned char kv_m1 = K[j - 1];
                    if (kv_m1 < 36 && DEC[step - 1][kv_m1] == p) TRY36(b + db - 2, 0, T.p_keep);
                }
                TRY36(b + db - 2, 1, T.p_del1);
                TRY36(b + db - 3, 2, T.p_del2);
                TRY36(b + db - 4, 3, T.p_del3);
            }
            dp_cur[b] = best; p_cur[b] = p;
        }
        #undef TRY36
        #pragma unroll
        for (int b = 0; b < BW; ++b) { dp_prev[b] = dp_cur[b]; p_prev[b] = p_cur[b]; }
        prev_base = cur_base;
        if (step == 15 && T.L_pre >= 28) {
            short m16 = NEG;
            for (int b = 0; b < BW; ++b) if (dp_prev[b] > m16) m16 = dp_prev[b];
            if (m16 < T.cut16) return NEG;
        }
    }
    short mx = NEG;
    for (int b = 0; b < BW; ++b) if (dp_prev[b] > mx) mx = dp_prev[b];
    return mx;
}

extern "C" {
__global__ void w2a_prefix_kernel(
    const unsigned char* __restrict__ K,
    const unsigned int* __restrict__ anchors,
    int n_anchors,
    const PreTask36* __restrict__ g_task,
    short* __restrict__ out_sc
) {
    __shared__ PreTask36 T;
    const int n_words = (int)(sizeof(PreTask36) / sizeof(int));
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
        short sc = run_pre36<36, 12>(K, anc, T, v);
        if (sc > best_sc) { best_sc = sc; best_v = v; }
    }
    out_sc[tid] = (best_sc <= -19000) ? (short)-20000 : (short)((best_sc & ~7) | (best_v & 7));
}

struct FullTask36 {
    int L, A, ctype, stride;
    float pf_keep, pf_del1, pf_del2, pf_del3, pf_del4;
    int step_off[256];
    unsigned char C[256], DEC[256][40];
    float Uf[32], Wf[5][32][32];
};

__global__ void w2a_full_kernel(
    const unsigned char* __restrict__ K,
    const unsigned int* __restrict__ cand_offsets,
    const unsigned int* __restrict__ cand_st_s,
    const unsigned int* __restrict__ cand_st_e,
    int n_cands,
    const FullTask36* __restrict__ g_task,
    float* __restrict__ out_full
) {
    __shared__ FullTask36 T;
    const int n_words = (int)(sizeof(FullTask36) / sizeof(int));
    const int* src_i = reinterpret_cast<const int*>(g_task);
    int* dst_i = reinterpret_cast<int*>(&T);
    for (int idx = threadIdx.x; idx < n_words; idx += blockDim.x) dst_i[idx] = src_i[idx];
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cands) return;

    const int BW = 72;
    const int pad = 28;
    const float NEG = -1e9f;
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
            unsigned char kv = K[j];
            unsigned char p = (kv < 36) ? T.DEC[0][kv] : 31;
            if (p < T.A) { dp_prev[b] = T.Uf[p]; p_prev[b] = p; }
        }
    }
    int prev_base = base0;
    for (int i = 1; i < T.L; ++i) {
        int cur_base = base0 + T.step_off[i];
        bool is_dbl = (T.C[i] == T.C[i - 1]);
        for (int b = 0; b < BW; ++b) {
            dp_cur[b] = NEG; p_cur[b] = 31;
            int j = cur_base + b;
            if (j < st_s + 2 || j >= st_e - 2) continue;
            unsigned char kv = K[j];
            unsigned char p = (kv < 36) ? T.DEC[i][kv] : 31;
            float best = NEG;
            if (p < T.A) {
                #define FTRY36(DJ, D, PEN) do { \
                    int bp = (j - (DJ)) - prev_base; \
                    if ((unsigned)bp < (unsigned)BW && dp_prev[bp] > -1e8f) { \
                        float v = dp_prev[bp] + T.Wf[(D)][p_prev[bp]][p] + (PEN); \
                        if (v > best) best = v; \
                    } \
                } while(0)
                if (!is_dbl) {
                    FTRY36(1, 0, T.pf_keep);
                    unsigned char kv_m1 = K[j - 1];
                    if (kv_m1 < 36 && T.DEC[i - 1][kv_m1] == p) FTRY36(2, 0, T.pf_keep);
                }
                FTRY36(2, 1, T.pf_del1);
                FTRY36(3, 2, T.pf_del2);
                FTRY36(4, 3, T.pf_del3);
                FTRY36(5, 4, T.pf_del4);
                #undef FTRY36
            }
            dp_cur[b] = best; p_cur[b] = p;
        }
        for (int b = 0; b < BW; ++b) { dp_prev[b] = dp_cur[b]; p_prev[b] = p_cur[b]; }
        prev_base = cur_base;
    }
    float mx = NEG;
    for (int b = 0; b < BW; ++b) if (dp_prev[b] > mx) mx = dp_prev[b];
    out_full[tid] = (mx <= -1e8f) ? -99.0f : (mx / (float)T.L);
}
}
"""


class Wave2ACudaRadar:
    """GDDR6-Resident Subsequence (V-DELETE p=0.187) & Modular V-SILENT (m=35, 36, K in 0..35) Multi-Register Radar."""

    def __init__(self, corp_path: str, profiles_npz_path: str, max_k_sym: int = 36):
        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")
        self.max_k_sym = max_k_sym
        self.nvrtc = ctypes.CDLL(os.path.join(TORCH_LIB, "nvrtc64_120_0.dll"))
        self.cuda = ctypes.CDLL("nvcuda.dll")

        prog = ctypes.c_void_p()
        self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), WAVE2A_CUDA_SRC.encode("utf-8"), b"w2a.cu", 0, None, None)
        opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_89", b"--use_fast_math")
        if self.nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
            opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_80", b"--use_fast_math")
            if self.nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
                lsz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(lsz.value)
                self.nvrtc.nvrtcGetProgramLog(prog, lbuf)
                raise RuntimeError(lbuf.value.decode("utf-8", errors="replace"))

        psz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
        pbuf = ctypes.create_string_buffer(psz.value)
        self.nvrtc.nvrtcGetPTX(prog, pbuf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        self.cuda.cuModuleLoadData(ctypes.byref(self.mod), pbuf)
        self.fn_pre = ctypes.c_void_p()
        self.fn_full = ctypes.c_void_p()
        self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_pre), self.mod, b"w2a_prefix_kernel")
        self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_full), self.mod, b"w2a_full_kernel")

        raw_b = open(corp_path, "rb").read()
        self.corp_np = np.frombuffer(raw_b, dtype=np.uint8).copy()
        self.d_K = torch.from_numpy(self.corp_np).cuda()

        is_valid = self.corp_np < max_k_sym
        padded = np.concatenate([[False], is_valid, [False]])
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        self.streams = [(int(i), int(s), int(e - s)) for i, (s, e) in enumerate(zip(starts, ends)) if (e - s) >= 80]

        stride = 8
        anc_l, sts_l, ste_l, sid_l = [], [], [], []
        for sid, st_s, st_l in self.streams:
            s0, s_lim = st_s + 16, st_s + st_l - 380
            if s0 <= s_lim:
                arr = np.arange(s0, s_lim + 1, stride, dtype=np.uint32)
                anc_l.append(arr)
                sts_l.append(np.full(len(arr), st_s, dtype=np.uint32))
                ste_l.append(np.full(len(arr), st_s + st_l, dtype=np.uint32))
                sid_l.append(np.full(len(arr), sid, dtype=np.int32))
        self.anc_np = np.concatenate(anc_l)
        self.sid_np = np.concatenate(sid_l)
        self.n_anc = int(len(self.anc_np))
        self.d_anc = torch.from_numpy(self.anc_np.view(np.int32)).cuda()
        self.d_sts = torch.from_numpy(np.concatenate(sts_l).view(np.int32)).cuda()
        self.d_ste = torch.from_numpy(np.concatenate(ste_l).view(np.int32)).cuda()
        self.d_sc = torch.empty(self.n_anc, dtype=torch.int16, device="cuda")

        pz = np.load(profiles_npz_path)
        self.profiles = []
        for ri in range(4):
            self.profiles.append({
                "u29": pz[f"u29_{ri}"], "b29": pz[f"b29_{ri}"],
                "u30": pz[f"u30_{ri}"], "b30": pz[f"b30_{ri}"],
            })
        self.d_pre_task = torch.empty(65536, dtype=torch.uint8, device="cuda")
        self.d_full_task = torch.empty(65536, dtype=torch.uint8, device="cuda")

    def _launch(self, fn, gx: int, bx: int, args: list):
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        r = self.cuda.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, ctypes.c_void_p(0), ptrs, ctypes.c_void_p(0))
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {r}")

    def scan_6variants(self, cipher: list[int], ctype: int, M: int, profile: int, A_plain: int = 30, top_k: int = 5) -> list[dict]:
        variants = [(rel, atb) for rel in (0, 1, 2) for atb in (0, 1)]
        n_var = 6
        L = min(len(cipher), 240)
        L_pre = min(L, 38)
        stride = 8
        mu = ((M / 29.0) * (M / (M - 1.0))) if ctype == 4 else 1.274
        step_off = np.asarray([int(round(mu * s)) for s in range(256)], dtype=np.int32)
        c_orig = np.asarray(cipher[:L], dtype=np.int32)

        c_all = np.zeros((6, 256), dtype=np.uint8)
        dec_all = np.full((6, 256, 40), 31, dtype=np.uint8)
        k_lim = self.max_k_sym
        k_arr = np.arange(k_lim, dtype=np.int32) % M
        for vi, (rel, atb) in enumerate(variants):
            c_all[vi, :L] = ((28 - c_orig) if atb else c_orig).astype(np.uint8)
            ce = c_all[vi, :L, None].astype(np.int32)
            if rel == 0: p_mat = (ce + M - k_arr[None, :]) % M
            elif rel == 1: p_mat = (ce + k_arr[None, :]) % M
            else: p_mat = (k_arr[None, :] + M - ce) % M
            p_mat = np.where(p_mat < A_plain, p_mat, 31)
            dec_all[vi, :L, :k_lim] = p_mat.astype(np.uint8)

        lm = self.profiles[profile]
        u_src = lm["u30"] if A_plain == 30 else lm["u29"]
        b_src = lm["b30"] if A_plain == 30 else lm["b29"]
        uf = np.zeros(32, dtype=np.float32); wf = np.zeros((5, 32, 32), dtype=np.float32)
        uf[:A_plain] = u_src; wf[:, :A_plain, :A_plain] = b_src + u_src[None, None, :]
        u16 = np.clip(np.rint(uf * 64.0), -16000, 16000).astype(np.int16)
        w16 = np.clip(np.rint(wf * 64.0), -16000, 16000).astype(np.int16)

        q_drop = ((M - 29.0) / M) if ctype == 4 else 0.187
        q_keep = 1.0 - q_drop
        pf_keep, pf_del1 = math.log(q_keep), math.log(q_drop * q_keep)
        pf_del2, pf_del3, pf_del4 = math.log((q_drop**2) * q_keep), math.log((q_drop**3) * q_keep), math.log((q_drop**4) * q_keep)
        pk16, pd1_16, pd2_16, pd3_16 = int(round(pf_keep * 64)), int(round(pf_del1 * 64)), int(round(pf_del2 * 64)), int(round(pf_del3 * 64))

        cal_step = max(1, self.n_anc // 2048)
        d_cal_anc = self.d_anc[::cal_step].contiguous()
        n_cal = int(len(d_cal_anc))
        d_cal_out = torch.empty(n_cal, dtype=torch.int16, device="cuda")
        tail_pre = (
            step_off[:48].tobytes() + np.ascontiguousarray(c_all[:, :48]).tobytes()
            + np.ascontiguousarray(dec_all[:, :48, :]).tobytes() + u16.tobytes() + w16.tobytes()
        )
        for lc in (16, L_pre):
            pb = struct.pack("<6i6h", min(L_pre, lc), A_plain, ctype, stride, n_var, 0, -19500, pk16, pd1_16, pd2_16, pd3_16, 0) + tail_pre
            self.d_pre_task[:len(pb)].copy_(torch.frombuffer(bytearray(pb), dtype=torch.uint8))
            self._launch(self.fn_pre, (n_cal + 255) // 256, 256, [
                ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_cal_anc.data_ptr()), ctypes.c_int32(n_cal),
                ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(d_cal_out.data_ptr()),
            ])
            vc = (d_cal_out & ~7).float(); vc = vc[vc > -15000]
            if lc == 16: mu16, sd16 = (float(vc.mean().item()), float(vc.std().item())) if len(vc) > 1 else (-500.0, 200.0)
            else: mu1, sd1 = (float(vc.mean().item()), float(vc.std().item())) if len(vc) > 1 else (-500.0, 200.0)

        cut16 = int(round(mu16 + 0.05 * sd16)) if L_pre >= 28 else -19500
        pb_full = struct.pack("<6i6h", L_pre, A_plain, ctype, stride, n_var, 0, cut16, pk16, pd1_16, pd2_16, pd3_16, 0) + tail_pre
        self.d_pre_task[:len(pb_full)].copy_(torch.frombuffer(bytearray(pb_full), dtype=torch.uint8))
        self._launch(self.fn_pre, (self.n_anc + 255) // 256, 256, [
            ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(self.d_anc.data_ptr()), ctypes.c_int32(self.n_anc),
            ctypes.c_uint64(self.d_pre_task.data_ptr()), ctypes.c_uint64(self.d_sc.data_ptr()),
        ])
        cut1 = int(round(mu1 + (2.05 if L <= 96 else 2.30) * sd1))
        prom_idx = torch.nonzero((self.d_sc & ~7) >= cut1, as_tuple=False).squeeze(1)
        if len(prom_idx) > 72000:
            _, ti = torch.topk(self.d_sc.index_select(0, prom_idx), k=72000)
            prom_idx = prom_idx.index_select(0, ti)
        elif len(prom_idx) < 64:
            _, prom_idx = torch.topk(self.d_sc, k=min(1024, self.n_anc))

        win_v = (self.d_sc.index_select(0, prom_idx) & 7).to(torch.int32)
        cal_idx = torch.arange(0, self.n_anc, max(1, self.n_anc // 1024), device="cuda", dtype=torch.long)[:1024]

        out_res = []
        for vi, (rel, atb) in enumerate(variants):
            p_vi = prom_idx[win_v == vi]
            if len(p_vi) < 32:
                p_vi = prom_idx[:min(512, len(prom_idx))]
            all_idx = torch.cat([p_vi, cal_idx])
            nc = int(len(all_idx))
            d_co = self.d_anc.index_select(0, all_idx)
            d_cs = self.d_sts.index_select(0, all_idx)
            d_ce = self.d_ste.index_select(0, all_idx)
            d_of = torch.empty(nc, dtype=torch.float32, device="cuda")
            fb = (
                struct.pack("<4i5f", L, A_plain, ctype, stride, pf_keep, pf_del1, pf_del2, pf_del3, pf_del4)
                + step_off[:256].tobytes() + c_all[vi, :256].tobytes() + dec_all[vi, :256, :].tobytes()
                + uf.tobytes() + wf.tobytes()
            )
            self.d_full_task[:len(fb)].copy_(torch.frombuffer(bytearray(fb), dtype=torch.uint8))
            self._launch(self.fn_full, (nc + 127) // 128, 128, [
                ctypes.c_uint64(self.d_K.data_ptr()), ctypes.c_uint64(d_co.data_ptr()),
                ctypes.c_uint64(d_cs.data_ptr()), ctypes.c_uint64(d_ce.data_ptr()),
                ctypes.c_int32(nc), ctypes.c_uint64(self.d_full_task.data_ptr()), ctypes.c_uint64(d_of.data_ptr()),
            ])
            np_vi = int(len(p_vi))
            vcf = d_of[np_vi:]; vcf = vcf[vcf > -50.0]
            muf = float(vcf.mean().item()) if len(vcf) else -3.5
            sdf = max(1e-4, float(vcf.std().item())) if len(vcf) > 1 else 0.1
            tv, tp = torch.topk(d_of[:np_vi], k=min(np_vi, max(top_k * 8, 48)))
            o_ai = p_vi.index_select(0, tp).cpu().numpy()
            tv_np = tv.cpu().numpy()
            hits = []
            for sv, ai in zip(tv_np, o_ai):
                if sv <= -50.0: continue
                off, sid = int(self.anc_np[ai]), int(self.sid_np[ai])
                if any(h["stream_id"] == sid and abs(h["key_offset"] - off) < 44 for h in hits): continue
                hits.append({
                    "rank": len(hits) + 1, "rel": rel, "atbash": atb,
                    "score_per_rune": round(float(sv), 5),
                    "z_full": round(float((sv - muf) / sdf), 3),
                    "stream_id": sid, "key_offset": off,
                })
                if len(hits) >= top_k: break
            out_res.append({"rel": rel, "atbash": atb, "null_mean": round(muf, 5), "null_sd": round(sdf, 5), "hits": hits})
        return out_res
