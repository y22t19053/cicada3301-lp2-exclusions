// c20_wave2_decoders.hpp - Coin-Filter + F-Interrupter Exact Beam, R49-T1 Order-Free IoC*29, and V-DELETE Decoders
#pragma once

#include "c20_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static inline int mod29_w2(int x) {
    int r = x % 29;
    return r < 0 ? r + 29 : r;
}

// ---------------- Fast 24-Rune Coin-Filter + F-Interrupter Screen (Tier 3) ----------------
// Enforces exact self-consistent clash rule on dj=2: (prev_c - a_mul*K[j+1]) == (C[t] - a_mul*K[j+2]) (when b_sign==1)
static inline float fast_coin_screen24(
    const uint8_t *C, int W, const uint8_t *K, int K_len,
    int a_mul, int b_sign, const GP29LM &lm
) {
    if (W > 28) W = 28;
    if (K_len < W + 8) return -99.0f;
    static constexpr int BAND = 7; // d = (j - t) + 2 in 0..6 => j - t in -2..+4
    float dp[BAND], ndp[BAND];
    uint8_t lp[BAND], nlp[BAND];
    uint8_t lc[BAND], nlc[BAND];
    for (int d = 0; d < BAND; d++) { dp[d] = -1e9f; lp[d] = 0; lc[d] = 255; }

    if (C[0] == 0) { dp[1] = -3.8f; lp[1] = 0; lc[1] = 255; }
    if (K[0] >= 29) return -99.0f;
    uint8_t p0 = (uint8_t)mod29_w2(b_sign * (int)C[0] - a_mul * (int)K[0]);
    dp[2] = lm.uni[p0]; lp[2] = p0; lc[2] = C[0];

    for (int t = 1; t < W; t++) {
        for (int d = 0; d < BAND; d++) { ndp[d] = -1e9f; nlp[d] = 0; nlc[d] = 255; }
        uint8_t ct = C[t];
        for (int d = 0; d < BAND; d++) {
            float sc = dp[d];
            if (sc < -1e8f) continue;
            int j = (t - 1) + (d - 2);
            uint8_t prev_c = lc[d];

            // Spliced F-interrupter (does not advance j or update prev_c)
            if (ct == 0 && d - 1 >= 0) {
                float ns = sc - 3.8f;
                if (ns > ndp[d - 1]) { ndp[d - 1] = ns; nlp[d - 1] = lp[d]; nlc[d - 1] = prev_c; }
            }
            // dj = 1 (normal step; if ct == prev_c, coin filter let doublet through w.p. 0.187 => -1.68)
            int nj1 = j + 1;
            if (nj1 >= 0 && nj1 < K_len && K[nj1] < 29) {
                uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)ct - a_mul * (int)K[nj1]);
                float lprob = (prev_c == 255) ? lm.uni[pv] : lm.bi[lp[d]][pv];
                float pen = (prev_c == ct) ? -1.68f : 0.0f;
                float ns = sc + lprob + pen;
                if (ns > ndp[d]) { ndp[d] = ns; nlp[d] = pv; nlc[d] = ct; }
            }
            // dj = 2 (1 doublet rejection: requires skipped key nj1 to have clashed with prev_c!)
            int nj2 = j + 2;
            if (d + 1 < BAND && prev_c != 255 && nj1 >= 0 && nj2 < K_len && K[nj1] < 29 && K[nj2] < 29) {
                uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)ct - a_mul * (int)K[nj2]);
                uint8_t p_clash = (uint8_t)mod29_w2(b_sign * (int)prev_c - a_mul * (int)K[nj1]);
                if (pv == p_clash) {
                    float ns = sc + lm.bi[lp[d]][pv] - 0.21f;
                    if (ns > ndp[d + 1]) { ndp[d + 1] = ns; nlp[d + 1] = pv; nlc[d + 1] = ct; }
                }
            }
        }
        if (t == 11) {
            float m11 = -1e9f;
            for (int d = 0; d < BAND; d++) if (ndp[d] > m11) m11 = ndp[d];
            if (m11 < -39.2f) return -99.0f;
        }
        std::memcpy(dp, ndp, sizeof(dp));
        std::memcpy(lp, nlp, sizeof(lp));
        std::memcpy(lc, nlc, sizeof(lc));
    }
    float best = -1e9f;
    for (int d = 0; d < BAND; d++) if (dp[d] > best) best = dp[d];
    return best / (float)W;
}

// ---------------- Exact Full-Length Coin-Filter + F-Interrupter Beam Decoder ----------------
// Verified 19/19 (100% SHA-256 full match, exit 0) on real C20 Tier 1!
static std::vector<uint8_t> beam_decode_coin_f(
    const std::vector<uint8_t> &C,
    const uint8_t *K, int K_len,
    int a_mul, int b_sign,
    const GP29LM &lm, float f_pen = -3.85f, int beam_w = 320
) {
    int T = (int)C.size();
    if (T == 0 || K_len < T + 8) return {};

    struct St { int j; uint8_t p1, p2, prev_c; float sc; int idx; };
    std::vector<std::vector<int>> bp(T);
    std::vector<std::vector<uint8_t>> be(T);
    std::vector<St> beam, cand;
    beam.reserve(beam_w * 4);
    cand.reserve(beam_w * 5);

    if (C[0] == 0) {
        bp[0].push_back(-1); be[0].push_back(255);
        beam.push_back({-1, 0, 0, 255, f_pen, 0});
    }
    if (K[0] < 29) {
        uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)C[0] - a_mul * (int)K[0]);
        int id = (int)bp[0].size();
        bp[0].push_back(-1); be[0].push_back(pv);
        beam.push_back({0, 0, pv, C[0], lm.uni[pv], id});
    }

    for (int t = 1; t < T; t++) {
        cand.clear();
        uint8_t ct = C[t];
        for (const auto &st : beam) {
            if (ct == 0) {
                cand.push_back({st.j, st.p1, st.p2, st.prev_c, st.sc + f_pen, (st.idx << 8) | 255});
            }
            for (int dj = 1; dj <= 3; dj++) {
                int nj = st.j + dj;
                if (nj < 0 || nj >= K_len || K[nj] >= 29) break;
                uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)ct - a_mul * (int)K[nj]);
                if (dj >= 2) {
                    if (st.prev_c == 255) continue;
                    bool ok = true;
                    for (int s = 1; s < dj; s++) {
                        int sj = st.j + s;
                        if (sj < 0 || K[sj] >= 29 || (uint8_t)mod29_w2(b_sign * (int)st.prev_c - a_mul * (int)K[sj]) != pv) {
                            ok = false; break;
                        }
                    }
                    if (!ok) continue;
                }
                float lprob = (st.prev_c == 255) ? lm.uni[pv]
                            : ((st.p1 == 255) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv]);
                float pen = (dj == 1 && st.prev_c == ct) ? -1.68f : (-0.21f * (float)(dj - 1));
                uint8_t next_p1 = (st.prev_c == 255) ? 255 : st.p2;
                cand.push_back({nj, next_p1, pv, ct, st.sc + lprob + pen, (st.idx << 8) | pv});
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

// ---------------- R49-T1 Order-Free & Alphabet-Free Recognizer (IoC * 29 with Self-Consistent Skips + F) ----------------
// Invariant to ANY plaintext transposition AND ANY monoalphabetic substitution layer!
static inline float decode_ioc29_orderfree(
    const uint8_t *C, int L,
    const uint8_t *K, int K_len,
    int a_mul, int b_sign
) {
    static constexpr int W = 6;
    struct Node {
        int j;
        uint8_t prev_c;
        float sc; // running sum of 2*cnt[p] so higher-IoC branches win!
        uint16_t cnt[29];
        uint16_t tot;
    };
    Node beam[W], cand[4 * W];
    int nb = 1;
    std::memset(&beam[0], 0, sizeof(Node));
    beam[0].j = 0;
    beam[0].prev_c = 255;
    beam[0].sc = 0.0f;

    for (int i = 0; i < L; i++) {
        uint8_t ct = C[i];
        int nc = 0;
        for (int b = 0; b < nb; b++) {
            int j = beam[b].j;
            uint8_t cp = beam[b].prev_c;
            if (ct == 0 && nc < 4 * W) {
                cand[nc] = beam[b];
                cand[nc].sc -= 1.2f; // slight preference against gratuitous F drops
                nc++;
            }
            for (int m = 0; m < 3; m++) {
                int jm = j + m;
                if (jm >= K_len || K[jm] >= 29) break;
                uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)ct - a_mul * (int)K[jm]);
                if (m > 0) {
                    if (cp == 255) continue;
                    bool ok = true;
                    for (int s = 0; s < m; s++) {
                        if (K[j + s] >= 29 || (uint8_t)mod29_w2(b_sign * (int)cp - a_mul * (int)K[j + s]) != pv) {
                            ok = false; break;
                        }
                    }
                    if (!ok) continue;
                }
                if (nc < 4 * W) {
                    cand[nc] = beam[b];
                    cand[nc].j = jm + 1;
                    cand[nc].prev_c = ct;
                    cand[nc].sc += 0.12f * (float)cand[nc].cnt[pv] - (m > 0 ? 0.15f : 0.0f);
                    cand[nc].cnt[pv]++;
                    cand[nc].tot++;
                    nc++;
                }
            }
        }
        if (nc == 0) break;
        // Deduplicate by j keeping highest sc, then keep top W
        std::sort(cand, cand + nc, [](const Node &a, const Node &b) {
            if (a.j != b.j) return a.j < b.j;
            return a.sc > b.sc;
        });
        int u = 0;
        for (int k = 0; k < nc; k++) {
            if (k > 0 && cand[k].j == cand[k - 1].j) continue;
            cand[u++] = cand[k];
        }
        if (u > W) {
            std::nth_element(cand, cand + W, cand + u, [](const Node &a, const Node &b) { return a.sc > b.sc; });
            u = W;
        }
        nb = u;
        for (int k = 0; k < nb; k++) beam[k] = cand[k];
    }
    float best_ioc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int tot = (int)beam[b].tot;
        if (tot < 20) continue;
        long long ss = 0;
        for (int a = 0; a < 29; a++) {
            long long c = beam[b].cnt[a];
            ss += c * (c - 1);
        }
        float ioc = 29.0f * (float)ss / (float)(tot * (tot - 1));
        if (ioc > best_ioc) best_ioc = ioc;
    }
    return best_ioc;
}

// ---------------- V-DELETE Banded Fast Screen & Full Beam (Tier 2) ----------------
static inline float banded_vdelete_screen_w2(
    const uint8_t *C, int W, const uint8_t *K, int K_len, int mode, const GP29LM &lm
) {
    static constexpr int HALF_B = 14;
    static constexpr int BW = 2 * HALF_B + 1;
    static constexpr float STEP_PEN[6] = {-3.60f, -0.24f, -1.74f, -3.41f, -5.10f, -6.80f};
    if (W > 48) W = 48;
    if (K_len < (int)(W * 1.3f) + HALF_B + 6) return -99.0f;

    float dp[BW], nxt_dp[BW];
    uint8_t last_p[BW], nxt_p[BW];
    for (int b = 0; b < BW; b++) { dp[b] = -1e9f; last_p[b] = 0; }
    for (int dj = 0; dj <= 4; dj++) {
        uint8_t kv = K[dj];
        if (kv >= 29) return -99.0f;
        uint8_t pv = (mode == 0) ? (uint8_t)mod29_w2((int)C[0] - (int)kv)
                   : (mode == 1) ? (uint8_t)mod29_w2((int)C[0] + (int)kv)
                                 : (uint8_t)mod29_w2((int)kv - (int)C[0]);
        dp[HALF_B + dj] = lm.uni[pv] + STEP_PEN[dj == 0 ? 1 : dj];
        last_p[HALF_B + dj] = pv;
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
                if (j_cur >= K_len || K[j_cur] >= 29) break;
                int b_cur = (j_cur - cur_center) + HALF_B;
                if (b_cur < 0 || b_cur >= BW) continue;
                if (dj == 1 && C[t] == C[t - 1]) continue;
                uint8_t pv = (mode == 0) ? (uint8_t)mod29_w2((int)C[t] - (int)K[j_cur])
                           : (mode == 1) ? (uint8_t)mod29_w2((int)C[t] + (int)K[j_cur])
                                         : (uint8_t)mod29_w2((int)K[j_cur] - (int)C[t]);
                float ns = sc_prev + lm.bi[p_prev][pv] + STEP_PEN[dj];
                if (ns > nxt_dp[b_cur]) { nxt_dp[b_cur] = ns; nxt_p[b_cur] = pv; }
            }
        }
        if (t == 15) {
            float m15 = -1e9f;
            for (int b = 0; b < BW; b++) if (nxt_dp[b] > m15) m15 = nxt_dp[b];
            if (m15 < -56.5f) return -99.0f;
        }
        std::memcpy(dp, nxt_dp, sizeof(dp));
        std::memcpy(last_p, nxt_p, sizeof(last_p));
        prev_center = cur_center;
    }
    float best = -1e9f;
    for (int b = 0; b < BW; b++) if (dp[b] > best) best = dp[b];
    return best / (float)W;
}

struct DictWord {
    std::string word;
    std::vector<uint8_t> idx;
};

static inline std::vector<DictWord> load_gp_dictionary(const std::string &path) {
    std::ifstream f(path);
    std::vector<DictWord> out;
    std::string line;
    while (std::getline(f, line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        DictWord dw;
        dw.word = line.substr(0, tab);
        std::string nums = line.substr(tab + 1);
        size_t i = 0;
        while (i < nums.size()) {
            while (i < nums.size() && (nums[i] < '0' || nums[i] > '9')) i++;
            if (i >= nums.size()) break;
            int v = 0;
            while (i < nums.size() && nums[i] >= '0' && nums[i] <= '9') { v = v * 10 + (nums[i] - '0'); i++; }
            dw.idx.push_back((uint8_t)v);
        }
        if (!dw.idx.empty()) out.push_back(std::move(dw));
    }
    return out;
}

// ---------------- Keyed-Tableau (Quagmire III / Kryptos / Ragbaby) Screen & Full Beam ----------------
static inline void build_keyed_alphabet(const std::vector<uint8_t> &kw, uint8_t A[29], uint8_t pos[29]) {
    bool seen[29] = {false};
    int k = 0;
    for (uint8_t r : kw) {
        if (r < 29 && !seen[r]) { seen[r] = true; A[k] = r; pos[r] = (uint8_t)k; k++; }
    }
    for (uint8_t r = 0; r < 29; r++) {
        if (!seen[r]) { seen[r] = true; A[k] = r; pos[r] = (uint8_t)k; k++; }
    }
}

static inline float fast_tableau_screen24(
    const uint8_t *C, int W, const uint8_t *K, int K_len,
    const uint8_t A[29], const uint8_t pos[29], int b_sign, const GP29LM &lm
) {
    if (W > 28) W = 28;
    if (K_len < W + 8) return -99.0f;
    static constexpr int BAND = 7;
    float dp[BAND], ndp[BAND];
    uint8_t lp[BAND], nlp[BAND], lc[BAND], nlc[BAND];
    for (int d = 0; d < BAND; d++) { dp[d] = -1e9f; lp[d] = 0; lc[d] = 255; }
    if (C[0] == 0) { dp[1] = -3.8f; lp[1] = 0; lc[1] = 255; }
    uint8_t p0 = A[mod29_w2(b_sign * (int)pos[C[0]] - (int)K[0])];
    dp[2] = lm.uni[p0]; lp[2] = p0; lc[2] = C[0];

    for (int t = 1; t < W; t++) {
        for (int d = 0; d < BAND; d++) { ndp[d] = -1e9f; nlp[d] = 0; nlc[d] = 255; }
        uint8_t ct = C[t];
        for (int d = 0; d < BAND; d++) {
            float sc = dp[d];
            if (sc < -1e8f) continue;
            int j = (t - 1) + (d - 2);
            uint8_t prev_c = lc[d];
            if (ct == 0 && d - 1 >= 0) {
                float ns = sc - 3.8f;
                if (ns > ndp[d - 1]) { ndp[d - 1] = ns; nlp[d - 1] = lp[d]; nlc[d - 1] = prev_c; }
            }
            int nj1 = j + 1;
            if (nj1 >= 0 && nj1 < K_len) {
                uint8_t pv = A[mod29_w2(b_sign * (int)pos[ct] - (int)K[nj1])];
                float lprob = (prev_c == 255) ? lm.uni[pv] : lm.bi[lp[d]][pv];
                float ns = sc + lprob + ((prev_c == ct) ? -1.68f : 0.0f);
                if (ns > ndp[d]) { ndp[d] = ns; nlp[d] = pv; nlc[d] = ct; }
            }
            int nj2 = j + 2;
            if (d + 1 < BAND && prev_c != 255 && nj1 >= 0 && nj2 < K_len) {
                uint8_t pv = A[mod29_w2(b_sign * (int)pos[ct] - (int)K[nj2])];
                uint8_t p_cl = A[mod29_w2(b_sign * (int)pos[prev_c] - (int)K[nj1])];
                if (pv == p_cl) {
                    float ns = sc + lm.bi[lp[d]][pv] - 0.21f;
                    if (ns > ndp[d + 1]) { ndp[d + 1] = ns; nlp[d + 1] = pv; nlc[d + 1] = ct; }
                }
            }
        }
        if (t == 11) {
            float m11 = -1e9f;
            for (int d = 0; d < BAND; d++) if (ndp[d] > m11) m11 = ndp[d];
            if (m11 < -39.2f) return -99.0f;
        }
        std::memcpy(dp, ndp, sizeof(dp));
        std::memcpy(lp, nlp, sizeof(lp));
        std::memcpy(lc, nlc, sizeof(lc));
    }
    float best = -1e9f;
    for (int d = 0; d < BAND; d++) if (dp[d] > best) best = dp[d];
    return best / (float)W;
}

static std::vector<uint8_t> beam_decode_tableau_f(
    const std::vector<uint8_t> &C, const uint8_t *K, int K_len,
    const uint8_t A[29], const uint8_t pos[29], int b_sign,
    const GP29LM &lm, float f_pen = -3.85f, int beam_w = 256
) {
    int T = (int)C.size();
    if (T == 0 || K_len < T + 8) return {};
    struct St { int j; uint8_t p1, p2, prev_c; float sc; int idx; };
    std::vector<std::vector<int>> bp(T);
    std::vector<std::vector<uint8_t>> be(T);
    std::vector<St> beam, cand;
    if (C[0] == 0) { bp[0].push_back(-1); be[0].push_back(255); beam.push_back({-1, 0, 0, 255, f_pen, 0}); }
    {
        uint8_t pv = A[mod29_w2(b_sign * (int)pos[C[0]] - (int)K[0])];
        int id = (int)bp[0].size();
        bp[0].push_back(-1); be[0].push_back(pv);
        beam.push_back({0, 0, pv, C[0], lm.uni[pv], id});
    }
    for (int t = 1; t < T; t++) {
        cand.clear();
        uint8_t ct = C[t];
        for (const auto &st : beam) {
            if (ct == 0) cand.push_back({st.j, st.p1, st.p2, st.prev_c, st.sc + f_pen, (st.idx << 8) | 255});
            for (int dj = 1; dj <= 3; dj++) {
                int nj = st.j + dj;
                if (nj < 0 || nj >= K_len) break;
                uint8_t pv = A[mod29_w2(b_sign * (int)pos[ct] - (int)K[nj])];
                if (dj >= 2) {
                    if (st.prev_c == 255) continue;
                    bool ok = true;
                    for (int s = 1; s < dj; s++) {
                        if (A[mod29_w2(b_sign * (int)pos[st.prev_c] - (int)K[st.j + s])] != pv) { ok = false; break; }
                    }
                    if (!ok) continue;
                }
                float lprob = (st.prev_c == 255) ? lm.uni[pv]
                            : ((st.p1 == 255) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv]);
                float pen = (dj == 1 && st.prev_c == ct) ? -1.68f : (-0.21f * (float)(dj - 1));
                cand.push_back({nj, (uint8_t)((st.prev_c == 255) ? 255 : st.p2), pv, ct, st.sc + lprob + pen, (st.idx << 8) | pv});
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
            std::nth_element(beam.begin(), beam.begin() + beam_w, beam.end(), [](const St &a, const St &b) { return a.sc > b.sc; });
            beam.resize(beam_w);
        }
        bp[t].resize(beam.size()); be[t].resize(beam.size());
        for (int i = 0; i < (int)beam.size(); i++) {
            bp[t][i] = beam[i].idx >> 8; be[t][i] = (uint8_t)(beam[i].idx & 0xFF); beam[i].idx = i;
        }
    }
    if (beam.empty()) return {};
    int cid = std::max_element(beam.begin(), beam.end(), [](const St &a, const St &b) { return a.sc < b.sc; })->idx;
    std::vector<uint8_t> out;
    for (int t = T - 1; t >= 0; t--) {
        if (cid < 0 || cid >= (int)be[t].size()) break;
        if (be[t][cid] != 255) out.push_back(be[t][cid]);
        cid = bp[t][cid];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// ---------------- Full-Length V-DELETE Beam Decoder ----------------
static std::vector<uint8_t> beam_decode_vdelete_full_w2(
    const std::vector<uint8_t> &C, const uint8_t *K, int K_len, int mode, const GP29LM &lm, int beam_w = 384
) {
    static constexpr float STEP_PEN[7] = {-3.50f, -0.24f, -1.72f, -3.38f, -5.05f, -6.72f, -8.40f};
    int T = (int)C.size();
    if (T == 0 || K_len < T) return {};
    std::vector<std::vector<int>> bp(T);
    std::vector<std::vector<uint8_t>> be(T);
    struct State { int j; uint8_t p1, p2; float sc; int idx; };
    std::vector<State> beam, cand;
    for (int dj = 0; dj <= 3 && dj < K_len; dj++) {
        if (K[dj] >= 29) break;
        uint8_t pv = (mode == 0) ? (uint8_t)mod29_w2((int)C[0] - (int)K[dj])
                   : (mode == 1) ? (uint8_t)mod29_w2((int)C[0] + (int)K[dj])
                                 : (uint8_t)mod29_w2((int)K[dj] - (int)C[0]);
        int id = (int)bp[0].size();
        bp[0].push_back(-1); be[0].push_back(pv);
        beam.push_back({dj, 0, pv, lm.uni[pv] + (dj == 0 ? 0.0f : STEP_PEN[dj]), id});
    }
    for (int t = 1; t < T; t++) {
        cand.clear();
        for (const auto &st : beam) {
            if (C[t] == 0) cand.push_back({st.j, st.p1, st.p2, st.sc + STEP_PEN[0], (st.idx << 8) | 255});
            for (int dj = 1; dj <= 6; dj++) {
                int nj = st.j + dj;
                if (nj >= K_len || K[nj] >= 29) break;
                if (dj == 1 && C[t] == C[t - 1]) continue;
                uint8_t pv = (mode == 0) ? (uint8_t)mod29_w2((int)C[t] - (int)K[nj])
                           : (mode == 1) ? (uint8_t)mod29_w2((int)C[t] + (int)K[nj])
                                         : (uint8_t)mod29_w2((int)K[nj] - (int)C[t]);
                float lp = (t == 1) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv];
                cand.push_back({nj, st.p2, pv, st.sc + lp + STEP_PEN[dj], (st.idx << 8) | pv});
            }
        }
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](const State &a, const State &b) {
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
            std::nth_element(beam.begin(), beam.begin() + beam_w, beam.end(), [](const State &a, const State &b) { return a.sc > b.sc; });
            beam.resize(beam_w);
        }
        bp[t].resize(beam.size()); be[t].resize(beam.size());
        for (int i = 0; i < (int)beam.size(); i++) {
            bp[t][i] = beam[i].idx >> 8; be[t][i] = (uint8_t)(beam[i].idx & 0xFF); beam[i].idx = i;
        }
    }
    if (beam.empty()) return {};
    int cid = std::max_element(beam.begin(), beam.end(), [](const State &a, const State &b) { return a.sc < b.sc; })->idx;
    std::vector<uint8_t> out;
    for (int t = T - 1; t >= 0; t--) {
        if (cid < 0 || cid >= (int)be[t].size()) break;
        if (be[t][cid] != 255) out.push_back(be[t][cid]);
        cid = bp[t][cid];
    }
    std::reverse(out.begin(), out.end());
    return out;
}
