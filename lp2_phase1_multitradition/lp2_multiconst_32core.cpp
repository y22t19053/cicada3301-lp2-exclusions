// Air-Gapped 32-Core C++17 Multi-Construction Running-Key Scanner for LP2 (Track 1A & 1B, v2 Fast + Exact F-Arc)
// Constructions:
//   0 = KEYSKIP1 (M=29, A=29, clash skip +1/+2)
//   1 = KEYSKIP2 (M=29, A=29, pair skip +2/+4 on clash)
//   2 = V-BACK   (M=29, A=29, backstep 0/-1 on clash at j_prev+1)
//   3 = V-DELETE (M=29, A=29, strict no-doublet + 18.7% rune/key deletion, d=0..4)
//   4 = V-SILENT (M in {35,36,37}, A=30 with sym 29 = space, silent c>=29, d=0..4)
// Relations:
//   0 = REL_ADD  : c = (p + k) % M  =>  p = (c' + M - k) % M
//   1 = REL_SUB  : c = (p - k) % M  =>  p = (c' + k) % M
//   2 = REL_KSUB : c = (k - p) % M  =>  p = (k + M - c') % M
// Atbash: 0 => c' = c, 1 => c' = 28 - c.
// F-Arc (`f_arc`): 1 => on raw cipher rune 0 (`F`), allow dj=0 unencrypted F/null interrupter arc!

#include "lp2_multiconst_types.hpp"
#include <cstdio>
#include <cstdlib>
#include <omp.h>

// Ultra-fast int16 prefix Viterbi (anchoring guarantees all j inside [st_start+4, st_end-4])
static float eval_prefix_i16(
    const PreparedTask& T, const ModeSpec& m, const uint8_t* K,
    uint32_t o, int i0, int len, int stride, int16_t cut16, int16_t* out_m16
) {
    static constexpr int16_t NEG = -20000;
    const int BW = (m.construction >= 3) ? 24 : 16;
    const int pad = (m.construction >= 3) ? 7 : 4;
    int16_t dp_prev[24], dp_cur[24];
    uint8_t p_prev[24], p_cur[24];

    for (int b = 0; b < BW; ++b) { dp_prev[b] = NEG; p_prev[b] = 31; }
    const int base0 = static_cast<int>(o) - pad;
    const uint8_t* dec0 = T.DEC[i0];
    for (int s0 = 0; s0 < stride; ++s0) {
        int b = pad + s0;
        uint8_t p = dec0[K[base0 + b]];
        if (p < T.A) {
            dp_prev[b] = T.U16[p];
            p_prev[b] = p;
        }
    }

    int prev_base = base0;
    const int ctype = m.construction;
    const bool use_f = (m.f_arc != 0);

    for (int step = 1; step < len; ++step) {
        const int i = i0 + step;
        const int cur_base = base0 + T.step_off[step];
        const int d_base = cur_base - prev_base;
        const bool is_doublet = (T.C[i] == T.C[i - 1]);
        const bool f_here = use_f && (T.is_f_raw[i] != 0);
        const uint8_t* dec_cur = T.DEC[i];
        const uint8_t* dec_prv = T.DEC[i - 1];

        for (int b = 0; b < BW; ++b) {
            int j = cur_base + b;
            uint8_t p = dec_cur[K[j]];
            int16_t best = NEG;
            uint8_t emit_p = p;

            if (p < T.A) {
                const int b_base = b + d_base;
                auto try_dj = [&](int dj, int d, int16_t pen) {
                    int bp = b_base - dj;
                    if (static_cast<unsigned>(bp) < static_cast<unsigned>(BW)) {
                        int16_t pv = dp_prev[bp];
                        if (pv > NEG / 2) {
                            int v = static_cast<int>(pv) + T.W16[d][p_prev[bp]][p] + pen;
                            if (v > best) best = static_cast<int16_t>(v);
                        }
                    }
                };

                if (ctype == 0) {
                    try_dj(1, 0, 0);
                    if (dec_prv[K[j - 1]] == p) {
                        try_dj(2, 0, -13);
                        if (dec_prv[K[j - 2]] == p) try_dj(3, 0, -26);
                    }
                } else if (ctype == 1) {
                    try_dj(1, 0, 0);
                    if (dec_prv[K[j - 2]] == p) {
                        try_dj(3, 0, -13);
                        if (dec_prv[K[j - 4]] == p) try_dj(5, 0, -26);
                    }
                } else if (ctype == 2) {
                    try_dj(1, 0, 0);
                    if (dec_prv[K[j + 1]] == p) {
                        try_dj(0, 0, -13);
                        if (dec_prv[K[j + 2]] == p) try_dj(-1, 0, -26);
                    }
                } else {
                    if (!is_doublet) {
                        try_dj(1, 0, T.p_keep);
                        if (dec_prv[K[j - 1]] == p) try_dj(2, 0, T.p_keep);
                    }
                    try_dj(2, 1, T.p_del1);
                    try_dj(3, 2, T.p_del2);
                    try_dj(4, 3, T.p_del3);
                }
            }

            if (f_here) {
                // Unencrypted F (rune 0) or null F pass-through without advancing key pointer (dj = 0)
                int bp0 = b + d_base;
                if (static_cast<unsigned>(bp0) < static_cast<unsigned>(BW) && dp_prev[bp0] > NEG / 2) {
                    int vf_lit = static_cast<int>(dp_prev[bp0]) + T.W16[0][p_prev[bp0]][0] - 16;
                    int vf_nul = static_cast<int>(dp_prev[bp0]) - 24;
                    int vf = std::max(vf_lit, vf_nul);
                    if (vf > best) {
                        best = static_cast<int16_t>(vf);
                        emit_p = (vf_lit >= vf_nul) ? 0 : p_prev[bp0];
                    }
                }
            }

            dp_cur[b] = best;
            p_cur[b] = emit_p;
        }
        std::memcpy(dp_prev, dp_cur, sizeof(int16_t) * BW);
        std::memcpy(p_prev, p_cur, sizeof(uint8_t) * BW);
        prev_base = cur_base;

        if (step == 16 && len >= 30) {
            int16_t m16 = NEG;
            for (int b = 0; b < BW; ++b) if (dp_prev[b] > m16) m16 = dp_prev[b];
            if (out_m16) *out_m16 = m16;
            if (m16 < cut16) return -99.0f;
        }
    }

    int16_t mx = NEG;
    for (int b = 0; b < BW; ++b) if (dp_prev[b] > mx) mx = dp_prev[b];
    return (mx <= NEG / 2) ? -99.0f : (static_cast<float>(mx) / (64.0f * len));
}

// Full-length float Viterbi with exact backpointers over wide band BW_FULL = 64
static float eval_full_viterbi(
    const PreparedTask& T, const ModeSpec& m, const uint8_t* K, uint32_t st_start, uint32_t st_end,
    uint32_t o, int stride, uint32_t& out_start, uint32_t& out_end, std::vector<int>* out_plain
) {
    static constexpr int BW = 64;
    static constexpr float NEG = -1e9f;
    const int pad = (m.construction >= 3) ? 24 : 16;
    float dp_prev[BW], dp_cur[BW];
    uint8_t p_prev[BW], p_cur[BW];
    std::vector<int8_t> back(out_plain ? (T.L * BW) : 0, -1);
    std::vector<uint8_t> psym(out_plain ? (T.L * BW) : 0, 0);

    for (int b = 0; b < BW; ++b) { dp_prev[b] = NEG; p_prev[b] = 31; }
    int base0 = static_cast<int>(o) - pad;
    for (int s0 = 0; s0 < stride + 2; ++s0) {
        int b = pad + s0 - 1;
        int j = base0 + b;
        if (b >= 0 && b < BW && j >= static_cast<int>(st_start) && j < static_cast<int>(st_end)) {
            uint8_t p = T.DEC[0][K[j]];
            if (p < T.A) {
                dp_prev[b] = T.Uf[p];
                p_prev[b] = p;
                if (out_plain) psym[b] = p;
            }
        }
    }

    int prev_base = base0;
    const int ctype = m.construction;
    const bool use_f = (m.f_arc != 0);

    for (int i = 1; i < T.L; ++i) {
        int cur_base = base0 + T.step_off[i];
        bool is_doublet = (T.C[i] == T.C[i - 1]);
        bool f_here = use_f && (T.is_f_raw[i] != 0);

        for (int b = 0; b < BW; ++b) {
            dp_cur[b] = NEG;
            p_cur[b] = 31;
            int j = cur_base + b;
            if (j < static_cast<int>(st_start) + 2 || j >= static_cast<int>(st_end) - 2) continue;
            uint8_t p = T.DEC[i][K[j]];
            uint8_t emit_p = p;

            float best = NEG;
            int best_bp = -1;
            if (p < T.A) {
                auto try_prev = [&](int dj, int d, float pen) {
                    int bp = (j - dj) - prev_base;
                    if (bp >= 0 && bp < BW && dp_prev[bp] > NEG * 0.5f) {
                        float v = dp_prev[bp] + T.Wf[d][p_prev[bp]][p] + pen;
                        if (v > best) { best = v; best_bp = bp; }
                    }
                };

                if (ctype == 0) {
                    try_prev(1, 0, 0.0f);
                    if (T.DEC[i - 1][K[j - 1]] == p) {
                        try_prev(2, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j - 2]] == p) try_prev(3, 0, 2.0f * T.pf_clash);
                    }
                } else if (ctype == 1) {
                    try_prev(1, 0, 0.0f);
                    if (j >= static_cast<int>(st_start) + 4 && T.DEC[i - 1][K[j - 2]] == p) {
                        try_prev(3, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j - 4]] == p) try_prev(5, 0, 2.0f * T.pf_clash);
                    }
                } else if (ctype == 2) {
                    try_prev(1, 0, 0.0f);
                    if (T.DEC[i - 1][K[j + 1]] == p) {
                        try_prev(0, 0, T.pf_clash);
                        if (T.DEC[i - 1][K[j + 2]] == p) try_prev(-1, 0, 2.0f * T.pf_clash);
                    }
                } else {
                    if (!is_doublet) {
                        try_prev(1, 0, T.pf_keep);
                        if (T.DEC[i - 1][K[j - 1]] == p) try_prev(2, 0, T.pf_keep);
                    }
                    try_prev(2, 1, T.pf_del1);
                    if (!is_doublet && T.DEC[i - 1][K[j - 1]] == p)
                        try_prev(3, 1, T.pf_del1 - 3.367f);
                    try_prev(3, 2, T.pf_del2);
                    try_prev(4, 3, T.pf_del3);
                    try_prev(5, 4, T.pf_del4);
                }
            }

            if (f_here) {
                int bp0 = j - prev_base;
                if (bp0 >= 0 && bp0 < BW && dp_prev[bp0] > NEG * 0.5f) {
                    float vf_lit = dp_prev[bp0] + T.Wf[0][p_prev[bp0]][0] - 0.25f;
                    float vf_nul = dp_prev[bp0] - 0.35f;
                    float vf = std::max(vf_lit, vf_nul);
                    if (vf > best) {
                        best = vf;
                        best_bp = bp0;
                        emit_p = (vf_lit >= vf_nul) ? 0 : 30; // 30 marks dropped null interrupter!
                    }
                }
            }

            dp_cur[b] = best;
            p_cur[b] = (emit_p == 30) ? p_prev[best_bp >= 0 ? best_bp : 0] : emit_p;
            if (out_plain) {
                back[i * BW + b] = static_cast<int8_t>(best_bp);
                psym[i * BW + b] = emit_p;
            }
        }
        std::memcpy(dp_prev, dp_cur, sizeof(float) * BW);
        std::memcpy(p_prev, p_cur, sizeof(uint8_t) * BW);
        prev_base = cur_base;
    }

    float mx = NEG;
    int best_b = -1;
    for (int b = 0; b < BW; ++b) {
        if (dp_prev[b] > mx) { mx = dp_prev[b]; best_b = b; }
    }
    if (best_b < 0 || mx <= NEG * 0.5f) return -99.0f;

    out_end = static_cast<uint32_t>(prev_base + best_b + 1);
    if (out_plain) {
        std::vector<int> rev_p;
        rev_p.reserve(T.L);
        int cb = best_b;
        int b0 = cb;
        for (int i = T.L - 1; i >= 0; --i) {
            uint8_t sym = psym[i * BW + cb];
            if (sym < 30) rev_p.push_back(static_cast<int>(sym));
            b0 = cb;
            if (i > 0) {
                cb = back[i * BW + cb];
                if (cb < 0) cb = 0;
            }
        }
        std::reverse(rev_p.begin(), rev_p.end());
        *out_plain = std::move(rev_p);
        out_start = static_cast<uint32_t>(base0 + b0);
    } else {
        out_start = o;
    }
    return mx / T.L;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <private_gp29.bin> <lp2_fast_lm.bin> <queries.bin> <out.json>\n", argv[0]);
        return 1;
    }
    ProfileLM prof[2];
    if (!load_lm(argv[2], prof)) { std::fprintf(stderr, "Failed to load LM\n"); return 2; }

    std::ifstream cf(argv[1], std::ios::binary | std::ios::ate);
    if (!cf) { std::fprintf(stderr, "Failed to open corpus\n"); return 3; }
    size_t csz = static_cast<size_t>(cf.tellg());
    cf.seekg(0);
    std::vector<uint8_t> blob(csz);
    cf.read(reinterpret_cast<char*>(blob.data()), csz);
    auto streams = extract_streams(blob);

    std::ifstream qf(argv[3], std::ios::binary);
    if (!qf) { std::fprintf(stderr, "Failed to open queries.bin\n"); return 4; }
    uint32_t n_queries = 0, n_modes = 0, top_k = 8;
    qf.read(reinterpret_cast<char*>(&n_queries), 4);
    qf.read(reinterpret_cast<char*>(&n_modes), 4);
    qf.read(reinterpret_cast<char*>(&top_k), 4);

    std::vector<ModeSpec> modes(n_modes);
    for (uint32_t i = 0; i < n_modes; ++i) {
        int32_t buf[8];
        qf.read(reinterpret_cast<char*>(buf), sizeof(buf));
        modes[i] = {buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]};
    }
    std::vector<Query> queries(n_queries);
    for (uint32_t i = 0; i < n_queries; ++i) {
        uint32_t ilen = 0, clen = 0;
        qf.read(reinterpret_cast<char*>(&ilen), 4);
        queries[i].id.resize(ilen);
        qf.read(&queries[i].id[0], ilen);
        qf.read(reinterpret_cast<char*>(&clen), 4);
        std::vector<uint8_t> cb(clen);
        qf.read(reinterpret_cast<char*>(cb.data()), clen);
        queries[i].cipher.assign(cb.begin(), cb.end());
    }

    std::fprintf(stderr, "[SCAN-INIT] corpus=%zu bytes, streams=%zu, queries=%u, modes=%u, threads=%d\n",
                 csz, streams.size(), n_queries, n_modes, omp_get_max_threads());

    std::ofstream out(argv[4], std::ios::binary);
    out << "{\n  \"n_streams\": " << streams.size() << ",\n  \"corpus_bytes\": " << csz << ",\n  \"results\": [\n";

    double t0 = omp_get_wtime();
    bool first_rec = true;

    for (uint32_t qi = 0; qi < n_queries; ++qi) {
        for (uint32_t mi = 0; mi < n_modes; ++mi) {
            const auto& q = queries[qi];
            const auto& m = modes[mi];
            PreparedTask T;
            prepare_task(q, m, prof[m.profile], T);

            const int stride = (m.construction >= 3) ? 6 : 8;
            const int need_span = T.step_off[T.L] + 44;
            const int left_pad = 12;

            std::vector<AnchorRef> anchors;
            anchors.reserve(csz / stride + 1024);
            for (size_t si = 0; si < streams.size(); ++si) {
                uint32_t s0 = streams[si].start + left_pad;
                uint32_t s_lim = streams[si].start + streams[si].length;
                if (s0 + need_span >= s_lim) continue;
                uint32_t max_o = s_lim - need_span;
                for (uint32_t o = s0; o <= max_o; o += stride) {
                    anchors.push_back({static_cast<int>(si), o});
                }
            }
            const size_t n_anc = anchors.size();
            if (n_anc == 0) continue;

            const int n_cal = static_cast<int>(std::min<size_t>(1024, n_anc));
            double s_m16 = 0, s2_m16 = 0, s_p1 = 0, s2_p1 = 0, s_p2 = 0, s2_p2 = 0, s_fl = 0, s2_fl = 0;
            int c_m16 = 0, c_p1 = 0, c_p2 = 0, c_fl = 0;
            #pragma omp parallel for reduction(+:s_m16,s2_m16,s_p1,s2_p1,s_p2,s2_p2,s_fl,s2_fl,c_m16,c_p1,c_p2,c_fl) schedule(static)
            for (int ci = 0; ci < n_cal; ++ci) {
                size_t idx = (static_cast<size_t>(ci) * n_anc) / n_cal;
                const auto& a = anchors[idx];
                const auto& st = streams[a.stream_idx];
                int16_t m16 = -20000;
                float v1 = eval_prefix_i16(T, m, blob.data(), a.offset, 0, T.L_pre1, stride, -20000, &m16);
                if (m16 > -10000) { s_m16 += m16; s2_m16 += static_cast<double>(m16) * m16; c_m16++; }
                if (v1 > -50.0f) { s_p1 += v1; s2_p1 += v1 * v1; c_p1++; }
                if (T.L_pre2 > 0) {
                    int off2 = T.step_off[40];
                    if (a.offset + off2 + 64 < st.start + st.length) {
                        float v2 = eval_prefix_i16(T, m, blob.data(), a.offset + off2, 40, T.L_pre2, stride + 4, -20000, nullptr);
                        if (v2 > -50.0f) { s_p2 += v2; s2_p2 += v2 * v2; c_p2++; }
                    }
                }
                uint32_t u0 = 0, u1 = 0;
                float vf = eval_full_viterbi(T, m, blob.data(), st.start, st.start + st.length, a.offset, stride, u0, u1, nullptr);
                if (vf > -50.0f) { s_fl += vf; s2_fl += vf * vf; c_fl++; }
            }

            double mu16 = (c_m16 > 0) ? (s_m16 / c_m16) : -500.0;
            double sd16 = (c_m16 > 1) ? std::sqrt(std::max(1.0, (s2_m16 / c_m16) - mu16 * mu16)) : 200.0;
            int16_t cut16 = static_cast<int16_t>(std::max(-19000.0, mu16 - 1.25 * sd16));

            float mu1 = (c_p1 > 0) ? static_cast<float>(s_p1 / c_p1) : -0.3f;
            float sd1 = (c_p1 > 1) ? std::sqrt(std::max(1e-6f, static_cast<float>(s2_p1 / c_p1) - mu1 * mu1)) : 0.15f;
            float mu2 = (c_p2 > 0) ? static_cast<float>(s_p2 / c_p2) : mu1;
            float sd2 = (c_p2 > 1) ? std::sqrt(std::max(1e-6f, static_cast<float>(s2_p2 / c_p2) - mu2 * mu2)) : sd1;
            float muf = (c_fl > 0) ? static_cast<float>(s_fl / c_fl) : -0.3f;
            float sdf = (c_fl > 1) ? std::sqrt(std::max(1e-6f, static_cast<float>(s2_fl / c_fl) - muf * muf)) : 0.10f;

            const float cut1_hi = mu1 + ((T.L <= 96) ? 1.75f : 2.15f) * sd1;
            const float cut1_lo = mu1 + 0.15f * sd1;
            const float cut2_hi = mu2 + 2.15f * sd2;

            int n_threads = omp_get_max_threads();
            std::vector<std::vector<Hit>> th_tops(n_threads);
            uint64_t promoted = 0;

            #pragma omp parallel reduction(+:promoted)
            {
                int tid = omp_get_thread_num();
                auto& local_top = th_tops[tid];
                float floor_sc = muf + 2.2f * sdf;

                #pragma omp for schedule(static, 4096)
                for (int64_t ai = 0; ai < static_cast<int64_t>(n_anc); ++ai) {
                    const auto& a = anchors[ai];
                    const auto& st = streams[a.stream_idx];
                    uint32_t st_s = st.start;
                    uint32_t st_e = st.start + st.length;

                    float v1 = eval_prefix_i16(T, m, blob.data(), a.offset, 0, T.L_pre1, stride, cut16, nullptr);
                    bool pass = (v1 >= cut1_hi);
                    if (!pass && T.L_pre2 > 0 && v1 >= cut1_lo) {
                        int off2 = T.step_off[40];
                        if (a.offset + off2 + 64 < st_e) {
                            float v2 = eval_prefix_i16(T, m, blob.data(), a.offset + off2, 40, T.L_pre2, stride + 4, cut16, nullptr);
                            if (v2 >= cut2_hi) pass = true;
                        }
                    }
                    if (!pass) continue;

                    promoted++;
                    uint32_t ks = 0, ke = 0;
                    float vf = eval_full_viterbi(T, m, blob.data(), st_s, st_e, a.offset, stride, ks, ke, nullptr);
                    if (vf < floor_sc && static_cast<int>(local_top.size()) >= static_cast<int>(top_k)) continue;
                    if (static_cast<int>(local_top.size()) >= static_cast<int>(top_k) && vf <= local_top.back().score_per_rune)
                        continue;

                    Hit h;
                    h.score_per_rune = vf;
                    h.score_total = vf * T.L;
                    h.z_full = (vf - muf) / sdf;
                    h.pre_score = v1;
                    eval_full_viterbi(T, m, blob.data(), st_s, st_e, a.offset, stride, ks, ke, &h.plain_idx);
                    h.key_offset = ks;
                    h.key_end = ke;
                    h.stream_id = st.id;
                    insert_top_hit(local_top, h, static_cast<int>(top_k));
                    if (static_cast<int>(local_top.size()) == static_cast<int>(top_k))
                        floor_sc = std::max(floor_sc, local_top.back().score_per_rune);
                }
            }

            std::vector<Hit> merged;
            for (const auto& lt : th_tops) {
                for (const auto& h : lt) insert_top_hit(merged, h, static_cast<int>(top_k));
            }

            if (!first_rec) out << ",\n";
            first_rec = false;
            char hdr[560];
            std::snprintf(
                hdr, sizeof(hdr),
                "    {\"query_id\": \"%s\", \"mode_id\": %d, \"construction\": %d, \"M\": %d, \"kmap\": %d, "
                "\"rel\": %d, \"atbash\": %d, \"profile\": %d, \"f_arc\": %d, \"L\": %d, \"n_anchors\": %zu, "
                "\"promoted\": %llu, \"null_mean\": %.5f, \"null_sd\": %.5f, \"hits\": [",
                q.id.c_str(), m.mode_id, m.construction, m.M, m.kmap, m.rel, m.atbash, m.profile, m.f_arc,
                T.L, n_anc, static_cast<unsigned long long>(promoted), muf, sdf
            );
            out << hdr;
            for (size_t hi = 0; hi < merged.size(); ++hi) {
                if (hi > 0) out << ", ";
                const auto& h = merged[hi];
                char hbuf[320];
                std::snprintf(
                    hbuf, sizeof(hbuf),
                    "{\"rank\": %zu, \"score_per_rune\": %.5f, \"z_full\": %.3f, \"stream_id\": %d, "
                    "\"key_offset\": %u, \"key_end\": %u, \"plain_idx\": [",
                    hi + 1, h.score_per_rune, h.z_full, h.stream_id, h.key_offset, h.key_end
                );
                out << hbuf;
                for (size_t pi = 0; pi < h.plain_idx.size(); ++pi) {
                    if (pi > 0) out << ",";
                    out << h.plain_idx[pi];
                }
                out << "]}";
            }
            out << "]}";
        }
        std::fprintf(stderr, "[SCAN-PROG] Completed query %u/%u (%s) at %.1fs\n",
                     qi + 1, n_queries, queries[qi].id.c_str(), omp_get_wtime() - t0);
    }

    out << "\n  ],\n  \"elapsed_sec\": " << (omp_get_wtime() - t0) << "\n}\n";
    std::fprintf(stderr, "[SCAN-DONE] All %u queries x %u modes finished in %.2fs\n",
                 n_queries, n_modes, omp_get_wtime() - t0);
    return 0;
}
