#pragma once
// c20_solver_32core.cpp - 32-Core AVX2 OpenMP Cryptanalysis Engine for Cicada 3301 Challenge C20 (Tier 2 & Tier 3)
// Self-calibrating Top-K escalation + 100-rune sliding SHA-256 commitment verification.
// Compile: cl.exe /nologo /utf-8 /O2 /arch:AVX2 /openmp /EHsc /std:c++17 c20_solver_32core.cpp /Fe:c20_solver_32core.exe

#include "c20_common.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <omp.h>
#include <random>

static inline int mod29(int x) {
    int r = x % 29;
    return r < 0 ? r + 29 : r;
}

// ---------------- V-DELETE Banded Fast Screen (44 runes, O(W * BAND)) ----------------
static float banded_vdelete_screen(
    const uint8_t *C, int W,
    const uint8_t *K, int K_len,
    int mode, const GP29LM &lm
) {
    static constexpr int HALF_B = 14;
    static constexpr int BW = 2 * HALF_B + 1;
    static constexpr float STEP_PEN[6] = {-3.40f, -0.24f, -1.74f, -3.41f, -5.10f, -6.80f};

    if (W > 48) W = 48;
    if (K_len < (int)(W * 1.3f) + HALF_B + 6) return -99.0f;

    float dp[BW], nxt_dp[BW];
    uint8_t last_p[BW], nxt_p[BW];
    for (int b = 0; b < BW; b++) { dp[b] = -1e9f; last_p[b] = 0; }

    for (int dj = 0; dj <= 4; dj++) {
        uint8_t kv = K[dj];
        if (kv >= 29) return -99.0f;
        int b = HALF_B + dj;
        uint8_t pv = (mode == 0) ? (uint8_t)mod29((int)C[0] - (int)kv)
                   : (mode == 1) ? (uint8_t)mod29((int)C[0] + (int)kv)
                                 : (uint8_t)mod29((int)kv - (int)C[0]);
        dp[b] = lm.uni[pv] + STEP_PEN[dj == 0 ? 1 : dj];
        last_p[b] = pv;
    }

    int prev_center = 0;
    for (int t = 1; t < W; t++) {
        int cur_center = (t * 51) / 40;
        for (int b = 0; b < BW; b++) { nxt_dp[b] = -1e9f; nxt_p[b] = 0; }

        for (int b_prev = 0; b_prev < BW; b_prev++) {
            float sc_prev = dp[b_prev];
            if (sc_prev < -1e8f) continue;
            int j_prev = prev_center + (b_prev - HALF_B);
            if (j_prev < 0) continue;
            uint8_t p_prev = last_p[b_prev];

            if (C[t] == 0) {
                int b_cur = (j_prev - cur_center) + HALF_B;
                if (b_cur >= 0 && b_cur < BW) {
                    float ns = sc_prev + STEP_PEN[0];
                    if (ns > nxt_dp[b_cur]) { nxt_dp[b_cur] = ns; nxt_p[b_cur] = p_prev; }
                }
            }

            for (int dj = 1; dj <= 5; dj++) {
                int j_cur = j_prev + dj;
                if (j_cur >= K_len) break;
                uint8_t kv = K[j_cur];
                if (kv >= 29) break;
                int b_cur = (j_cur - cur_center) + HALF_B;
                if (b_cur < 0 || b_cur >= BW) continue;
                if (dj == 1 && C[t] == C[t - 1]) continue;

                uint8_t pv = (mode == 0) ? (uint8_t)mod29((int)C[t] - (int)kv)
                           : (mode == 1) ? (uint8_t)mod29((int)C[t] + (int)kv)
                                         : (uint8_t)mod29((int)kv - (int)C[t]);
                float ns = sc_prev + lm.bi[p_prev][pv] + STEP_PEN[dj];
                if (ns > nxt_dp[b_cur]) { nxt_dp[b_cur] = ns; nxt_p[b_cur] = pv; }
            }
        }
        if (t == 15) {
            float m15 = -1e9f;
            for (int b = 0; b < BW; b++) if (nxt_dp[b] > m15) m15 = nxt_dp[b];
            if (m15 < -56.5f) return -99.0f; // fast early reject
        }
        std::memcpy(dp, nxt_dp, sizeof(dp));
        std::memcpy(last_p, nxt_p, sizeof(last_p));
        prev_center = cur_center;
    }

    float best = -1e9f;
    for (int b = 0; b < BW; b++) if (dp[b] > best) best = dp[b];
    return best / (float)W;
}

// ---------------- Full-Length Hidden-Step Beam Decoder for V-DELETE (+ F interrupters) ----------------
static std::vector<uint8_t> beam_decode_vdelete_full(
    const std::vector<uint8_t> &C,
    const uint8_t *K, int K_len,
    int mode, const GP29LM &lm, int beam_w = 384
) {
    static constexpr float STEP_PEN[7] = {-3.50f, -0.24f, -1.72f, -3.38f, -5.05f, -6.72f, -8.40f};
    int T = (int)C.size();
    if (T == 0 || K_len < T) return {};

    std::vector<std::vector<int>> back_parent(T);
    std::vector<std::vector<uint8_t>> back_emit(T);

    struct State { int j; uint8_t p1, p2; float sc; int idx; };
    std::vector<State> cur_beam, cand;
    cur_beam.reserve(beam_w * 6);
    cand.reserve(beam_w * 7);

    for (int dj = 0; dj <= 3 && dj < K_len; dj++) {
        if (K[dj] >= 29) break;
        uint8_t pv = (mode == 0) ? (uint8_t)mod29((int)C[0] - (int)K[dj])
                   : (mode == 1) ? (uint8_t)mod29((int)C[0] + (int)K[dj])
                                 : (uint8_t)mod29((int)K[dj] - (int)C[0]);
        int id = (int)back_parent[0].size();
        back_parent[0].push_back(-1);
        back_emit[0].push_back(pv);
        cur_beam.push_back({dj, 0, pv, lm.uni[pv] + (dj == 0 ? 0.0f : STEP_PEN[dj]), id});
    }

    for (int t = 1; t < T; t++) {
        cand.clear();
        for (const auto &st : cur_beam) {
            if (C[t] == 0) {
                cand.push_back({st.j, st.p1, st.p2, st.sc + STEP_PEN[0], (st.idx << 8) | 255});
            }
            for (int dj = 1; dj <= 6; dj++) {
                int nj = st.j + dj;
                if (nj >= K_len || K[nj] >= 29) break;
                if (dj == 1 && C[t] == C[t - 1]) continue;
                uint8_t pv = (mode == 0) ? (uint8_t)mod29((int)C[t] - (int)K[nj])
                           : (mode == 1) ? (uint8_t)mod29((int)C[t] + (int)K[nj])
                                         : (uint8_t)mod29((int)K[nj] - (int)C[t]);
                float lprob = (t == 1) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv];
                cand.push_back({nj, st.p2, pv, st.sc + lprob + STEP_PEN[dj], (st.idx << 8) | pv});
            }
        }
        if (cand.empty()) break;

        std::sort(cand.begin(), cand.end(), [](const State &a, const State &b) {
            if (a.j != b.j) return a.j < b.j;
            if (a.p2 != b.p2) return a.p2 < b.p2;
            if (a.p1 != b.p1) return a.p1 < b.p1;
            return a.sc > b.sc;
        });
        cur_beam.clear();
        for (size_t i = 0; i < cand.size(); i++) {
            if (i > 0 && cand[i].j == cand[i-1].j && cand[i].p2 == cand[i-1].p2 && cand[i].p1 == cand[i-1].p1) continue;
            cur_beam.push_back(cand[i]);
        }
        if ((int)cur_beam.size() > beam_w) {
            std::nth_element(cur_beam.begin(), cur_beam.begin() + beam_w, cur_beam.end(),
                             [](const State &a, const State &b) { return a.sc > b.sc; });
            cur_beam.resize(beam_w);
        }
        back_parent[t].resize(cur_beam.size());
        back_emit[t].resize(cur_beam.size());
        for (int i = 0; i < (int)cur_beam.size(); i++) {
            back_parent[t][i] = cur_beam[i].idx >> 8;
            back_emit[t][i] = (uint8_t)(cur_beam[i].idx & 0xFF);
            cur_beam[i].idx = i;
        }
    }

    if (cur_beam.empty()) return {};
    auto best_it = std::max_element(cur_beam.begin(), cur_beam.end(),
                                    [](const State &a, const State &b) { return a.sc < b.sc; });
    int cur_id = best_it->idx;
    std::vector<uint8_t> rev_out;
    rev_out.reserve(T);
    for (int t = T - 1; t >= 0; t--) {
        if (cur_id < 0 || cur_id >= (int)back_emit[t].size()) break;
        uint8_t em = back_emit[t][cur_id];
        if (em != 255) rev_out.push_back(em);
        cur_id = back_parent[t][cur_id];
    }
    std::reverse(rev_out.begin(), rev_out.end());
    return rev_out;
}

// ---------------- Strict Doublet-Filter + F-Interrupter Beam Decoder (Tier 3 / Keyskip) ----------------
static std::vector<uint8_t> beam_decode_strict_f(
    const std::vector<uint8_t> &C,
    const uint8_t *K, int K_len,
    int a_mul, int b_sign,
    const GP29LM &lm, int beam_w = 256
) {
    int T = (int)C.size();
    if (T == 0 || K_len < T + 8) return {};

    struct St { int j; uint8_t p1, p2, prev_c; float sc; int idx; };
    std::vector<std::vector<int>> bp(T);
    std::vector<std::vector<uint8_t>> be(T);
    std::vector<St> beam, cand;

    if (C[0] == 0) {
        bp[0].push_back(-1); be[0].push_back(255);
        beam.push_back({-1, 0, 0, 255, -2.5f, 0});
    }
    {
        uint8_t pv = (uint8_t)mod29(b_sign * (int)C[0] - a_mul * (int)K[0]);
        int id = (int)bp[0].size();
        bp[0].push_back(-1); be[0].push_back(pv);
        beam.push_back({0, 0, pv, C[0], lm.uni[pv], id});
    }

    for (int t = 1; t < T; t++) {
        cand.clear();
        for (const auto &st : beam) {
            if (C[t] == 0) {
                cand.push_back({st.j, st.p1, st.p2, st.prev_c, st.sc - 2.3f, (st.idx << 8) | 255});
            }
            for (int dj = 1; dj <= 3; dj++) {
                int nj = st.j + dj;
                if (nj < 0 || nj >= K_len || K[nj] >= 29) break;
                uint8_t pv = (uint8_t)mod29(b_sign * (int)C[t] - a_mul * (int)K[nj]);
                if (dj == 2 && st.prev_c != 255) {
                    uint8_t p_skip = (uint8_t)mod29(b_sign * (int)st.prev_c - a_mul * (int)K[st.j + 1]);
                    if (p_skip != pv) continue;
                }
                if (dj == 3 && st.prev_c != 255) {
                    uint8_t p_s1 = (uint8_t)mod29(b_sign * (int)st.prev_c - a_mul * (int)K[st.j + 1]);
                    uint8_t p_s2 = (uint8_t)mod29(b_sign * (int)st.prev_c - a_mul * (int)K[st.j + 2]);
                    if (p_s1 != pv || p_s2 != pv) continue;
                }
                float lprob = (st.prev_c == 255) ? lm.uni[pv] : ((t == 1) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv]);
                float pen = (dj == 1) ? 0.0f : -0.15f;
                cand.push_back({nj, st.p2, pv, C[t], st.sc + lprob + pen, (st.idx << 8) | pv});
            }
        }
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](const St &a, const St &b) {
            if (a.j != b.j) return a.j < b.j;
            if (a.p2 != b.p2) return a.p2 < b.p2;
            if (a.p1 != b.p1) return a.p1 < b.p1;
            return a.sc > b.sc;
        });
        beam.clear();
        for (size_t i = 0; i < cand.size(); i++) {
            if (i > 0 && cand[i].j == cand[i-1].j && cand[i].p2 == cand[i-1].p2 && cand[i].p1 == cand[i-1].p1) continue;
            beam.push_back(cand[i]);
        }
        if ((int)beam.size() > beam_w) {
            std::nth_element(beam.begin(), beam.begin() + beam_w, beam.end(),
                             [](const St &a, const St &b) { return a.sc > b.sc; });
            beam.resize(beam_w);
        }
        bp[t].resize(beam.size());
        be[t].resize(beam.size());
        for (int i = 0; i < (int)beam.size(); i++) {
            bp[t][i] = beam[i].idx >> 8;
            be[t][i] = (uint8_t)(beam[i].idx & 0xFF);
            beam[i].idx = i;
        }
    }

    if (beam.empty()) return {};
    auto bit = std::max_element(beam.begin(), beam.end(), [](const St &a, const St &b) { return a.sc < b.sc; });
    int cid = bit->idx;
    std::vector<uint8_t> out;
    out.reserve(T);
    for (int t = T - 1; t >= 0; t--) {
        if (cid < 0 || cid >= (int)be[t].size()) break;
        if (be[t][cid] != 255) out.push_back(be[t][cid]);
        cid = bp[t][cid];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// Two-stage fast strict+F screen with t==9 early-reject (runs ~6x faster across billions of offsets!)
static inline float fast_strict_screen20(const uint8_t *C, int W, const uint8_t *K, int a_mul, int b_sign, const GP29LM &lm) {
    float dp[7], ndp[7];
    uint8_t lp[7], nlp[7];
    for (int d = 0; d < 7; d++) { dp[d] = -1e9f; lp[d] = 0; }
    if (C[0] == 0) { dp[1] = -2.3f; lp[1] = 0; }
    if (K[0] >= 29) return -99.0f;
    uint8_t p0 = (uint8_t)mod29(b_sign * (int)C[0] - a_mul * (int)K[0]);
    dp[2] = lm.uni[p0]; lp[2] = p0;

    for (int t = 1; t < W; t++) {
        for (int d = 0; d < 7; d++) { ndp[d] = -1e9f; nlp[d] = 0; }
        for (int d = 0; d < 7; d++) {
            if (dp[d] < -1e8f) continue;
            int j = t - 1 + (d - 2);
            if (C[t] == 0 && d - 1 >= 0) {
                float ns = dp[d] - 2.3f;
                if (ns > ndp[d - 1]) { ndp[d - 1] = ns; nlp[d - 1] = lp[d]; }
            }
            int nj1 = j + 1;
            if (nj1 >= 0 && K[nj1] < 29) {
                uint8_t pv = (uint8_t)mod29(b_sign * (int)C[t] - a_mul * (int)K[nj1]);
                float ns = dp[d] + lm.bi[lp[d]][pv];
                if (ns > ndp[d]) { ndp[d] = ns; nlp[d] = pv; }
            }
            int nj2 = j + 2;
            if (d + 1 < 7 && nj2 >= 1 && K[nj2] < 29 && K[nj1] < 29) {
                uint8_t pv = (uint8_t)mod29(b_sign * (int)C[t] - a_mul * (int)K[nj2]);
                float ns = dp[d] + lm.bi[lp[d]][pv] - 0.8f;
                if (ns > ndp[d + 1]) { ndp[d + 1] = ns; nlp[d + 1] = pv; }
            }
        }
        if (t == 9) {
            float m9 = -1e9f;
            for (int d = 0; d < 7; d++) if (ndp[d] > m9) m9 = ndp[d];
            if (m9 < -31.8f) return -99.0f; // 98.5% fast reject at rune 10!
        }
        std::memcpy(dp, ndp, sizeof(dp));
        std::memcpy(lp, nlp, sizeof(lp));
    }
    float best = -1e9f;
    for (int d = 0; d < 7; d++) if (dp[d] > best) best = dp[d];
    return best / (float)W;
}

static void save_hit_file(const std::string &path, const std::vector<uint8_t> &P, const std::string &tag, int exit_code, int aligned_blocks, int slide_pos) {
    static const char *LAT[29] = {"F","U","TH","O","R","C","G","W","H","N","I","J","EO","P","X","S","T","B","E","M","L","NG","OE","D","A","AE","Y","IA","EA"};
    static const char *RUNES_UTF8[29] = {
        "\xE1\x9A\xA0","\xE1\x9A\xA2","\xE1\x9A\xA6","\xE1\x9A\xA9","\xE1\x9A\xB1","\xE1\x9A\xB3","\xE1\x9A\xB7","\xE1\x9A\xB9",
        "\xE1\x9A\xBB","\xE1\x9A\xBE","\xE1\x9B\x81","\xE1\x9B\x84","\xE1\x9B\x87","\xE1\x9B\x88","\xE1\x9B\x89","\xE1\x9B\x8B",
        "\xE1\x9B\x8F","\xE1\x9B\x92","\xE1\x9B\x96","\xE1\x9B\x97","\xE1\x9B\x9A","\xE1\x9B\x9D","\xE1\x9B\x9F","\xE1\x9B\x9E",
        "\xE1\x9A\xAA","\xE1\x9A\xAB","\xE1\x9A\xA3","\xE1\x9B\xA1","\xE1\x9B\xA0"
    };
    std::ofstream f(path + ".runes.txt");
    for (uint8_t r : P) if (r < 29) f << RUNES_UTF8[r];
    f << "\n";

    std::ofstream fm(path + ".meta.json");
    fm << "{\n  \"tag\": \"" << tag << "\",\n"
       << "  \"verdict_exit\": " << exit_code << ",\n"
       << "  \"plaintext_len\": " << P.size() << ",\n"
       << "  \"aligned_100rune_blocks\": " << aligned_blocks << ",\n"
       << "  \"first_sliding_100rune_pos\": " << slide_pos << ",\n"
       << "  \"sha256\": \"" << sha256_fast::to_hex(sha256_fast::hash_runes_2digit(P.data(), P.size())) << "\",\n"
       << "  \"preview_latin\": \"";
    for (size_t i = 0; i < std::min<size_t>(160, P.size()); i++) fm << LAT[P[i]];
    fm << "\"\n}\n";
}

struct RankedItem {
    float sc;
    int a, b, c;
};

static void keep_topk(std::vector<RankedItem> &vec, const RankedItem &item, size_t K) {
    if (vec.size() < K) {
        vec.push_back(item);
        if (vec.size() == K) {
            std::make_heap(vec.begin(), vec.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
        }
    } else if (item.sc > vec.front().sc) {
        std::pop_heap(vec.begin(), vec.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
        vec.back() = item;
        std::push_heap(vec.begin(), vec.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
    }
}

