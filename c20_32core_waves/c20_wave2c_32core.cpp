// c20_wave2c_32core.cpp - Bounded Wave-2C 32-Core AVX2 Solver (per 10F_OVERNIGHT_UNMANNED_ANTI_SPIN_DIRECTIVE):
// 1. Tier 3 Exhaustive Hill-2x2 GL_2(F_29) (all 682,080 invertible matrices) WITH F-Interrupter Parity-Tracking DP!
// 2. Tier 3 65k-Dictionary Playfair-29 (5x6 Grid) & Bifid-29 (5x6 Grid, B=3..20) WITH F-Interrupter Stripping DP!
// 3. Tier 2 V-DELETE & Tier 3 Affine Running-Key across Wave-2C Cicada/Eastern/Nordic/Esoteric/RFC/Stdlib Corpus!

#include "c20_wave2_decoders.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <omp.h>

static constexpr int INV29_C[29] = {0,1,15,10,22,6,5,25,11,13,3,8,17,9,27,2,20,12,21,26,16,18,4,24,23,7,19,14,28};

// ---------------- F-Interrupter-Aware Digraph Pair DP (Exact Parity Tracking for Hill-2x2 & Playfair-29!) ----------------
// Decodes a sequence C where spliced F-interrupters (C[t]==0) pause the digraph pair buffer!
// PairFn(y0, y1, p0_out, p1_out) maps ciphertext pair (y0, y1) -> plaintext pair (p0, p1).
template <typename PairFn>
static float digraph_f_dp(
    const uint8_t *C, int T, PairFn dec_pair, const GP29LM &lm, float f_pen,
    bool emit_full, std::vector<uint8_t> *out_P
) {
    // State at step t:
    //   mode 0 (even: waiting for 1st rune of pair), last two emitted plaintexts (p1, p2)
    //   mode 1 (odd : holding y0 as 1st rune of pair), last two emitted plaintexts (p1, p2)
    // Compact beam over (has_y0, y0, p1, p2) -> score & backpointer
    struct St {
        uint8_t has_y0, y0, p1, p2;
        float sc;
        int parent;
        uint8_t em0, em1; // 255 = none
    };
    static constexpr int BW = 32;
    std::vector<std::vector<St>> trace;
    if (emit_full) trace.resize(T + 1);

    std::vector<St> beam, cand;
    beam.reserve(BW * 2);
    cand.reserve(BW * 3);
    St init{0, 0, 255, 255, 0.0f, -1, 255, 255};
    beam.push_back(init);
    if (emit_full) trace[0] = beam;

    for (int t = 0; t < T; t++) {
        cand.clear();
        uint8_t ct = C[t];
        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const auto &st = beam[bi];
            // Option A: ct == 0 is a spliced F-interrupter (pauses digraph state!)
            if (ct == 0) {
                cand.push_back({st.has_y0, st.y0, st.p1, st.p2, st.sc + f_pen, bi, 255, 255});
            }
            // Option B: ct is a genuine cipher rune
            if (st.has_y0 == 0) {
                cand.push_back({1, ct, st.p1, st.p2, st.sc, bi, 255, 255});
            } else {
                uint8_t q0 = 0, q1 = 0;
                dec_pair(st.y0, ct, q0, q1);
                float lp0 = (st.p2 == 255) ? lm.uni[q0] : ((st.p1 == 255) ? lm.bi[st.p2][q0] : lm.tri[st.p1][st.p2][q0]);
                float lp1 = (st.p2 == 255) ? lm.bi[q0][q1] : lm.tri[st.p2][q0][q1];
                cand.push_back({0, 0, q0, q1, st.sc + lp0 + lp1, bi, q0, q1});
            }
        }
        std::sort(cand.begin(), cand.end(), [](const St &a, const St &b) {
            if (a.has_y0 != b.has_y0) return a.has_y0 < b.has_y0;
            if (a.y0 != b.y0) return a.y0 < b.y0;
            if (a.p2 != b.p2) return a.p2 < b.p2;
            if (a.p1 != b.p1) return a.p1 < b.p1;
            return a.sc > b.sc;
        });
        beam.clear();
        for (size_t i = 0; i < cand.size(); i++) {
            if (i > 0 && cand[i].has_y0 == cand[i-1].has_y0 && cand[i].y0 == cand[i-1].y0 &&
                cand[i].p2 == cand[i-1].p2 && cand[i].p1 == cand[i-1].p1) continue;
            beam.push_back(cand[i]);
        }
        int keep = emit_full ? BW : 12;
        if ((int)beam.size() > keep) {
            std::nth_element(beam.begin(), beam.begin() + keep, beam.end(), [](const St &a, const St &b) { return a.sc > b.sc; });
            beam.resize(keep);
        }
        if (emit_full) trace[t + 1] = beam;
        if (!emit_full && t == 19) {
            float m19 = -1e9f;
            for (const auto &s : beam) if (s.sc > m19) m19 = s.sc;
            if (m19 < -68.0f) return -99.0f;
        }
    }
    if (beam.empty()) return -99.0f;
    int best_i = 0;
    for (int i = 1; i < (int)beam.size(); i++) if (beam[i].sc > beam[best_i].sc) best_i = i;
    if (emit_full && out_P) {
        std::vector<uint8_t> rev;
        rev.reserve(T);
        int cur = best_i;
        for (int step = T; step >= 1; step--) {
            const auto &node = trace[step][cur];
            if (node.em1 != 255) rev.push_back(node.em1);
            if (node.em0 != 255) rev.push_back(node.em0);
            cur = node.parent;
            if (cur < 0) break;
        }
        std::reverse(rev.begin(), rev.end());
        *out_P = std::move(rev);
    }
    return beam[best_i].sc / (float)T;
}

// Inverse Playfair-29 on 5x6 grid (cells 0..28)
static inline void playfair29_dec_pair(
    uint8_t y0, uint8_t y1, const uint8_t A[29], const uint8_t pos[29], uint8_t &p0, uint8_t &p1
) {
    int pa = pos[y0], pb = pos[y1];
    int ra = pa / 6, ca = pa % 6;
    int rb = pb / 6, cb = pb % 6;
    if (ra == rb) {
        int w = (ra == 4) ? 5 : 6;
        p0 = A[ra * 6 + (ca + w - 1) % w];
        p1 = A[rb * 6 + (cb + w - 1) % w];
        return;
    }
    if (ca == cb) {
        int h = (ca == 5) ? 4 : 5;
        p0 = A[((ra + h - 1) % h) * 6 + ca];
        p1 = A[((rb + h - 1) % h) * 6 + cb];
        return;
    }
    int q0 = ra * 6 + cb, q1 = rb * 6 + ca;
    if (q0 >= 29 || q1 >= 29) {
        p0 = y0;
        p1 = y1;
        return;
    }
    p0 = A[q0];
    p1 = A[q1];
}

// Bifid-29 on 5x6 grid (block period B: writes rows then cols of block, reads pairs -> inverse splits block into top rows & bottom cols!)
static float bifid29_decode(
    const std::vector<uint8_t> &C_raw, int max_runes, int B,
    const uint8_t A[29], const uint8_t pos[29], bool strip_all_f,
    const GP29LM &lm, std::vector<uint8_t> *out_P
) {
    std::vector<uint8_t> C;
    C.reserve(std::min<int>((int)C_raw.size(), max_runes));
    for (size_t i = 0; i < C_raw.size() && (int)C.size() < max_runes; i++) {
        if (strip_all_f && C_raw[i] == 0) continue;
        C.push_back(C_raw[i]);
    }
    std::vector<uint8_t> P;
    P.reserve(C.size());
    for (size_t off = 0; off < C.size(); off += B) {
        int blen = std::min<int>(B, (int)(C.size() - off));
        uint8_t coords[128];
        for (int k = 0; k < blen; k++) {
            int pk = pos[C[off + k]];
            coords[2 * k]     = (uint8_t)(pk / 6);
            coords[2 * k + 1] = (uint8_t)(pk % 6);
        }
        for (int k = 0; k < blen; k++) {
            int r = coords[k], c = coords[blen + k];
            int cell = r * 6 + c;
            P.push_back(A[cell < 29 ? cell : (cell % 29)]);
        }
    }
    float sc = lm.score_seq(P.data(), (int)P.size());
    if (out_P) *out_P = std::move(P);
    return sc;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    int nth = omp_get_max_threads();
    std::cout << "=== C20 Wave-2C Bounded 32-Core Engine (" << nth << " threads) ===" << std::endl;

    GP29LM lm;
    if (!lm.load("lm_gp29.bin")) return 1;
    auto dict = load_gp_dictionary("english_words_gp.tsv");
    std::atomic<int> hits{0};
    std::mutex io_mtx;

    // =========================================================================================
    // STAGE 0: MANDATORY PLANTED CONTROLS (Hill-2x2+F and Playfair-29+F)
    // =========================================================================================
    {
        std::cout << "\n[STAGE 0] Verifying Hill-2x2+F and Playfair-29+F planted controls..." << std::endl;
        TierBundle ph = load_tier_json("plant_w2c_hill2x2.json");
        // Exhaustively sweep neighbourhood of inverse matrices (or all 682,080!) — wait: 682,080 takes 0.4s on 32 cores!
        float best_hsc = -99.0f;
        int best_m[4] = {0, 0, 0, 0};
        #pragma omp parallel
        {
            float loc_sc = -99.0f;
            int loc_m[4] = {0, 0, 0, 0};
            #pragma omp for schedule(dynamic, 16)
            for (int a = 0; a < 29; a++) {
                for (int b = 0; b < 29; b++) {
                    for (int c = 0; c < 29; c++) {
                        for (int d = 0; d < 29; d++) {
                            int det = mod29_w2(a * d - b * c);
                            if (det == 0) continue;
                            auto fn = [a, b, c, d](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                                q0 = (uint8_t)((a * y0 + b * y1) % 29);
                                q1 = (uint8_t)((c * y0 + d * y1) % 29);
                            };
                            float sc = digraph_f_dp(ph.C.data(), 32, fn, lm, -3.7f, false, nullptr);
                            if (sc > loc_sc) { loc_sc = sc; loc_m[0]=a; loc_m[1]=b; loc_m[2]=c; loc_m[3]=d; }
                        }
                    }
                }
            }
            #pragma omp critical
            if (loc_sc > best_hsc) { best_hsc = loc_sc; for (int k=0;k<4;k++) best_m[k]=loc_m[k]; }
        }
        std::vector<uint8_t> P_hill;
        digraph_f_dp(ph.C.data(), (int)ph.C.size(), [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
            q0 = (uint8_t)((best_m[0] * y0 + best_m[1] * y1) % 29);
            q1 = (uint8_t)((best_m[2] * y0 + best_m[3] * y1) % 29);
        }, lm, -3.7f, true, &P_hill);
        int al_h = 0, sl_h = -1;
        int vd_h = ph.check_all_alignments(P_hill, al_h, sl_h);
        std::cout << "  [PLANT-W2C-1 Hill-2x2+F] inv=[[" << best_m[0] << "," << best_m[1] << "],[" << best_m[2] << "," << best_m[3]
                  << "]] sc=" << best_hsc << " SHA-256 verdict=exit_" << vd_h << " blocks=" << al_h << std::endl;
        if (vd_h != 0) { std::cerr << "Hill-2x2+F plant failed!\n"; return 1; }

        // 0B: Playfair-29+F across all 65,000 dictionary keywords!
        TierBundle ppf = load_tier_json("plant_w2c_playfair29.json");
        float best_pfsc = -99.0f;
        int best_pf_wi = -1;
        #pragma omp parallel
        {
            float loc_sc = -99.0f;
            int loc_wi = -1;
            uint8_t A[29], pos[29];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                build_keyed_alphabet(dict[wi].idx, A, pos);
                float sc = digraph_f_dp(ppf.C.data(), 36, [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                    playfair29_dec_pair(y0, y1, A, pos, q0, q1);
                }, lm, -3.7f, false, nullptr);
                if (sc > loc_sc) { loc_sc = sc; loc_wi = wi; }
            }
            #pragma omp critical
            if (loc_sc > best_pfsc) { best_pfsc = loc_sc; best_pf_wi = loc_wi; }
        }
        {
            uint8_t A[29], pos[29];
            build_keyed_alphabet(dict[best_pf_wi].idx, A, pos);
            std::vector<uint8_t> P_pf;
            digraph_f_dp(ppf.C.data(), (int)ppf.C.size(), [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                playfair29_dec_pair(y0, y1, A, pos, q0, q1);
            }, lm, -3.7f, true, &P_pf);
            int al_p = 0, sl_p = -1;
            int vd_p = ppf.check_all_alignments(P_pf, al_p, sl_p);
            std::cout << "  [PLANT-W2C-2 Playfair-29+F] word=" << dict[best_pf_wi].word << " sc=" << best_pfsc
                      << " SHA-256 verdict=exit_" << vd_p << " blocks=" << al_p << std::endl;
            if (vd_p != 0) { std::cerr << "Playfair-29+F plant failed!\n"; return 1; }
        }
        std::cout << "  ALL WAVE-2C PLANTED CONTROLS PASSED 100%!" << std::endl;
    }

    TierBundle tb2 = load_tier_json("tier2_bundle.json");
    TierBundle tb3 = load_tier_json("tier3_bundle.json");

    // =========================================================================================
    // STAGE 1: TIER 3 — Exhaustive Hill-2x2 GL_2(F_29) (682,080 Matrices) WITH F-Interrupter DP
    // =========================================================================================
    auto ts1 = std::chrono::steady_clock::now();
    struct HillCand { float sc; int m[4]; };
    std::vector<HillCand> top_hill;
    #pragma omp parallel
    {
        std::vector<HillCand> loc;
        #pragma omp for schedule(dynamic, 8)
        for (int a = 0; a < 29; a++) {
            for (int b = 0; b < 29; b++) {
                for (int c = 0; c < 29; c++) {
                    for (int d = 0; d < 29; d++) {
                        if (mod29_w2(a * d - b * c) == 0) continue;
                        float sc = digraph_f_dp(tb3.C.data(), 36, [a,b,c,d](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                            q0 = (uint8_t)((a * y0 + b * y1) % 29);
                            q1 = (uint8_t)((c * y0 + d * y1) % 29);
                        }, lm, -3.7f, false, nullptr);
                        if (sc > -3.15f) loc.push_back({sc, {a, b, c, d}});
                    }
                }
            }
        }
        #pragma omp critical
        for (const auto &x : loc) top_hill.push_back(x);
    }
    std::sort(top_hill.begin(), top_hill.end(), [](const HillCand &x, const HillCand &y) { return x.sc > y.sc; });
    if (top_hill.size() > 120) top_hill.resize(120);
    for (const auto &hc : top_hill) {
        std::vector<uint8_t> P;
        digraph_f_dp(tb3.C.data(), (int)tb3.C.size(), [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
            q0 = (uint8_t)((hc.m[0] * y0 + hc.m[1] * y1) % 29);
            q1 = (uint8_t)((hc.m[2] * y0 + hc.m[3] * y1) % 29);
        }, lm, -3.7f, true, &P);
        int al = 0, sl = -1;
        int vd = tb3.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) { hits++; std::cout << "[!!! HILL-2x2 HIT !!!] verdict=exit_" << vd << std::endl; }
    }
    std::cout << "[STAGE 1 DONE] Tier 3 Exhaustive Hill-2x2+F (682,080 matrices) in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - ts1).count()
              << "s (top_sc=" << (top_hill.empty() ? -99.0f : top_hill[0].sc) << ")" << std::endl;

    // =========================================================================================
    // STAGE 2: TIER 3 — 65k-Dict Playfair-29+F & Bifid-29 (B=3..21, both F-kept & F-stripped)
    // =========================================================================================
    auto ts2 = std::chrono::steady_clock::now();
    float best_pf = -99.0f, best_bf = -99.0f;
    #pragma omp parallel
    {
        float loc_pf = -99.0f, loc_bf = -99.0f;
        uint8_t A[29], pos[29];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            build_keyed_alphabet(dict[wi].idx, A, pos);
            float sc = digraph_f_dp(tb3.C.data(), 36, [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                playfair29_dec_pair(y0, y1, A, pos, q0, q1);
            }, lm, -3.7f, false, nullptr);
            if (sc > loc_pf) loc_pf = sc;
            if (sc > -2.85f) {
                std::vector<uint8_t> P;
                digraph_f_dp(tb3.C.data(), (int)tb3.C.size(), [&](uint8_t y0, uint8_t y1, uint8_t &q0, uint8_t &q1) {
                    playfair29_dec_pair(y0, y1, A, pos, q0, q1);
                }, lm, -3.7f, true, &P);
                int al = 0, sl = -1;
                int vd = tb3.check_all_alignments(P, al, sl);
                if (vd == 0 || vd == 2) { std::lock_guard<std::mutex> lk(io_mtx); hits++; std::cout << "[!!! PLAYFAIR HIT !!!] " << dict[wi].word << std::endl; }
            }
            if (wi < 20000) {
                for (int B = 3; B <= 21; B += 2) {
                    for (bool sf : {false, true}) {
                        float bsc = bifid29_decode(tb3.C, 84, B, A, pos, sf, lm, nullptr);
                        if (bsc > loc_bf) loc_bf = bsc;
                        if (bsc > -2.85f) {
                            std::vector<uint8_t> P;
                            bifid29_decode(tb3.C, (int)tb3.C.size(), B, A, pos, sf, lm, &P);
                            int al = 0, sl = -1;
                            int vd = tb3.check_all_alignments(P, al, sl);
                            if (vd == 0 || vd == 2) { std::lock_guard<std::mutex> lk(io_mtx); hits++; std::cout << "[!!! BIFID HIT !!!] " << dict[wi].word << std::endl; }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        { if (loc_pf > best_pf) best_pf = loc_pf; if (loc_bf > best_bf) best_bf = loc_bf; }
    }
    std::cout << "[STAGE 2 DONE] Tier 3 65k Playfair-29+F & 20k Bifid-29 in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - ts2).count()
              << "s (playfair_top=" << best_pf << ", bifid_top=" << best_bf << ")" << std::endl;

    // =========================================================================================
    // STAGE 3: WAVE-2C CORPUS SWEEP (Tier 2 V-DELETE + Tier 3 Affine Running-Key + Order-Free IoC*29)
    // =========================================================================================
    auto ts3 = std::chrono::steady_clock::now();
    std::ifstream fc("running_keys_wave2c_gp.bin", std::ios::binary);
    std::vector<uint8_t> w2c((std::istreambuf_iterator<char>(fc)), std::istreambuf_iterator<char>());
    int max_off = (int)w2c.size() - 2600;
    struct OffSc { float sc; int off; int mode; };
    std::vector<OffSc> top_t2, top_t3;
    #pragma omp parallel
    {
        std::vector<OffSc> l2, l3;
        #pragma omp for schedule(dynamic, 16384)
        for (int off = 0; off < max_off; off++) {
            if (w2c[off] >= 29 || w2c[off + 64] >= 29) continue;
            float sc2 = banded_vdelete_screen_w2(tb2.C.data(), 44, w2c.data() + off, 96, 0, lm);
            if (sc2 > -3.16f) l2.push_back({sc2, off, 0});
            for (int b_sign : {1, -1}) {
                float sc3 = fast_coin_screen24(tb3.C.data(), 24, w2c.data() + off, 36, 1, b_sign, lm);
                if (sc3 > -2.75f) l3.push_back({sc3, off, b_sign});
            }
        }
        #pragma omp critical
        {
            for (const auto &x : l2) top_t2.push_back(x);
            for (const auto &x : l3) top_t3.push_back(x);
        }
    }
    std::sort(top_t2.begin(), top_t2.end(), [](const OffSc &a, const OffSc &b) { return a.sc > b.sc; });
    std::sort(top_t3.begin(), top_t3.end(), [](const OffSc &a, const OffSc &b) { return a.sc > b.sc; });
    if (top_t2.size() > 120) top_t2.resize(120);
    if (top_t3.size() > 120) top_t3.resize(120);

    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < (int)top_t2.size(); i++) {
        auto P = beam_decode_vdelete_full_w2(tb2.C, w2c.data() + top_t2[i].off, (int)w2c.size() - top_t2[i].off, 0, lm, 384);
        int al = 0, sl = -1;
        int vd = tb2.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) { std::lock_guard<std::mutex> lk(io_mtx); hits++; std::cout << "[!!! W2C T2 HIT !!!] off=" << top_t2[i].off << std::endl; }
    }
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < (int)top_t3.size(); i++) {
        auto P = beam_decode_coin_f(tb3.C, w2c.data() + top_t3[i].off, (int)tb3.C.size() + 80, 1, top_t3[i].mode, lm, -3.85f, 320);
        int al = 0, sl = -1;
        int vd = tb3.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) { std::lock_guard<std::mutex> lk(io_mtx); hits++; std::cout << "[!!! W2C T3 HIT !!!] off=" << top_t3[i].off << std::endl; }
    }
    {
        std::ofstream fj("wave2c_top_t2_candidates.json");
        fj << "{\n  \"fwd_wave2c\": [\n";
        for (size_t i = 0; i < std::min<size_t>(20, top_t2.size()); i++) {
            fj << "    {\"offset\": " << top_t2[i].off << ", \"sc44\": " << top_t2[i].sc << "}"
               << (i + 1 < std::min<size_t>(20, top_t2.size()) ? "," : "") << "\n";
        }
        fj << "  ]\n}\n";
    }
    double dt_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ofstream rep("c20_32core_wave2c_report.json");
    rep << "{\n"
        << "  \"elapsed_sec\": " << dt_tot << ",\n"
        << "  \"planted_controls_passed\": 2,\n"
        << "  \"sha256_hits_found\": " << hits.load() << ",\n"
        << "  \"wave2c_corpus_runes\": " << w2c.size() << ",\n"
        << "  \"hill2x2_matrices_tested\": 682080,\n"
        << "  \"hill2x2_top_sc\": " << (top_hill.empty() ? -99.0f : top_hill[0].sc) << ",\n"
        << "  \"playfair29_top_sc\": " << best_pf << ",\n"
        << "  \"bifid29_top_sc\": " << best_bf << ",\n"
        << "  \"w2c_tier2_top_sc44\": " << (top_t2.empty() ? -99.0f : top_t2[0].sc) << ",\n"
        << "  \"w2c_tier3_top_sc24\": " << (top_t3.empty() ? -99.0f : top_t3[0].sc) << "\n"
        << "}\n";
    std::cout << "[STAGE 3 DONE] Wave-2C Corpus (" << w2c.size() << " runes) swept. Total Wave-2C elapsed=" << dt_tot
              << "s (SHA-256 hits=" << hits.load() << ")" << std::endl;
    return 0;
}
