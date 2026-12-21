// c20_wave2b_32core.cpp - 32-Core AVX2 Wave-2B Solver:
// (1) Fixed Tier 2 V-DELETE 37.3M Wave-2 Gutenberg + 80.8M Reversed + 65k Dict Sweep (no threshold truncation!)
// (2) Tier 3 2013-Era Hand Ciphers: Keyed-Tableau (Quagmire III) Progressive/RunSum, Ragbaby-29, Word-Gematria-Sum, Multiplicative F_29.

#include "c20_wave2_decoders.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <omp.h>

struct CandB {
    float sc;
    int kind;
    int id1;
    int id2;
    int id3;
};

static inline void push_topb(std::vector<CandB> &v, const CandB &c, size_t K) {
    if (v.size() < K) {
        v.push_back(c);
        if (v.size() == K) std::make_heap(v.begin(), v.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    } else if (c.sc > v.front().sc) {
        std::pop_heap(v.begin(), v.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
        v.back() = c;
        std::push_heap(v.begin(), v.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    }
}

static std::vector<int> load_int_array_json(const std::string &path, const std::string &key = "") {
    std::ifstream f(path);
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t start = 0;
    if (!key.empty()) {
        auto p = txt.find("\"" + key + "\"");
        if (p != std::string::npos) start = txt.find('[', p);
    } else {
        start = txt.find('[');
    }
    auto rb = txt.find(']', start);
    std::vector<int> out;
    if (start == std::string::npos || rb == std::string::npos) return out;
    size_t i = start + 1;
    while (i < rb) {
        while (i < rb && (txt[i] < '0' || txt[i] > '9')) i++;
        if (i >= rb) break;
        int v = 0;
        while (i < rb && txt[i] >= '0' && txt[i] <= '9') { v = v * 10 + (txt[i] - '0'); i++; }
        out.push_back(v);
    }
    return out;
}

static void save_hit_b(const std::string &prefix, const std::vector<uint8_t> &P, const std::string &tag, int verdict, int al, int sl) {
    static const char *LAT[29] = {"F","U","TH","O","R","C","G","W","H","N","I","J","EO","P","X","S","T","B","E","M","L","NG","OE","D","A","AE","Y","IA","EA"};
    static const char *RUNES_UTF8[29] = {
        "\xE1\x9A\xA0","\xE1\x9A\xA2","\xE1\x9A\xA6","\xE1\x9A\xA9","\xE1\x9A\xB1","\xE1\x9A\xB3","\xE1\x9A\xB7","\xE1\x9A\xB9",
        "\xE1\x9A\xBB","\xE1\x9A\xBE","\xE1\x9B\x81","\xE1\x9B\x84","\xE1\x9B\x87","\xE1\x9B\x88","\xE1\x9B\x89","\xE1\x9B\x8B",
        "\xE1\x9B\x8F","\xE1\x9B\x92","\xE1\x9B\x96","\xE1\x9B\x97","\xE1\x9B\x9A","\xE1\x9B\x9D","\xE1\x9B\x9F","\xE1\x9B\x9E",
        "\xE1\x9A\xAA","\xE1\x9A\xAB","\xE1\x9A\xA3","\xE1\x9B\xA1","\xE1\x9B\xA0"
    };
    std::ofstream fr(prefix + ".runes.txt");
    for (uint8_t r : P) if (r < 29) fr << RUNES_UTF8[r];
    fr << "\n";
    std::ofstream fm(prefix + ".meta.json");
    fm << "{\n  \"tag\": \"" << tag << "\",\n  \"verdict_exit\": " << verdict
       << ",\n  \"aligned_blocks\": " << al << ",\n  \"slide_pos\": " << sl << ",\n  \"preview\": \"";
    for (size_t i = 0; i < std::min<size_t>(180, P.size()); i++) fm << LAT[P[i]];
    fm << "\"\n}\n";
}

// Ragbaby-29 word-by-word decoder (accounts for coin-filter skips inside each word + spliced F-interrupters!)
static std::vector<uint8_t> decode_ragbaby_words(
    const std::vector<uint8_t> &C, const std::vector<int> &word_ends,
    const uint8_t A[29], const uint8_t pos[29],
    int init_off, int sw, int sk_dir, int b_sign, const GP29LM &lm, float &out_avg_sc
) {
    std::vector<uint8_t> P;
    P.reserve(C.size());
    int start = 0;
    uint8_t prev_c = 255;
    float tot_sc = 0.0f;
    for (size_t w_i = 0; w_i < word_ends.size(); w_i++) {
        int end = std::min<int>(word_ends[w_i], (int)C.size());
        if (end <= start) continue;
        int wlen = end - start;
        uint8_t K_word[64];
        int klim = std::min<int>(64, wlen + 8);
        for (int k = 0; k < klim; k++) {
            K_word[k] = (uint8_t)mod29_w2(init_off + sw * (int)w_i + sk_dir * k);
        }
        // Small word-local DP over k_step (allows 0..2 coin-filter skips + F-interrupter)
        struct WSt { int k; uint8_t p1, p2, lc; float sc; std::vector<uint8_t> em; };
        uint8_t init_p1 = (P.size() >= 2) ? P[P.size() - 2] : 255;
        uint8_t init_p2 = (P.size() >= 1) ? P.back() : 255;
        std::vector<WSt> beam = {{0, init_p1, init_p2, prev_c, 0.0f, {}}};
        for (int t = start; t < end; t++) {
            uint8_t ct = C[t];
            std::vector<WSt> nxt;
            for (const auto &st : beam) {
                if (ct == 0) {
                    auto cp_st = st;
                    cp_st.sc -= 3.7f;
                    nxt.push_back(std::move(cp_st));
                }
                for (int dk = 1; dk <= 2; dk++) {
                    int nk = st.k + dk - 1;
                    if (nk >= klim) break;
                    uint8_t pv = A[mod29_w2(b_sign * (int)pos[ct] - (int)K_word[nk])];
                    if (dk == 2) {
                        if (st.lc == 255 || A[mod29_w2(b_sign * (int)pos[st.lc] - (int)K_word[st.k])] != pv) continue;
                    }
                    float lp = (st.p2 == 255) ? lm.uni[pv] : ((st.p1 == 255) ? lm.bi[st.p2][pv] : lm.tri[st.p1][st.p2][pv]);
                    float pen = (dk == 1 && st.lc == ct) ? -1.68f : (dk == 2 ? -0.21f : 0.0f);
                    WSt ns{st.k + dk, st.p2, pv, ct, st.sc + lp + pen, st.em};
                    ns.em.push_back(pv);
                    nxt.push_back(std::move(ns));
                }
            }
            if (nxt.empty()) break;
            std::sort(nxt.begin(), nxt.end(), [](const WSt &a, const WSt &b) { return a.sc > b.sc; });
            if (nxt.size() > 8) nxt.resize(8);
            beam = std::move(nxt);
        }
        if (!beam.empty()) {
            tot_sc += beam[0].sc;
            prev_c = beam[0].lc;
            for (uint8_t r : beam[0].em) P.push_back(r);
        }
        start = end;
    }
    out_avg_sc = P.empty() ? -99.0f : (tot_sc / (float)P.size());
    return P;
}

int main() {
    auto t0_all = std::chrono::steady_clock::now();
    int nth = omp_get_max_threads();
    std::cout << "=== C20 Wave-2B 32-Core Hand-Cipher & Fixed V-DELETE Engine (" << nth << " threads) ===" << std::endl;

    GP29LM lm;
    if (!lm.load("lm_gp29.bin")) return 1;
    auto dict = load_gp_dictionary("english_words_gp.tsv");
    std::atomic<int> hits{0};
    std::mutex io_mtx;

    // =========================================================================================
    // STAGE 0: MANDATORY PLANTED CONTROLS (V-DELETE threshold check, Quagmire-Prog, Ragbaby-29)
    // =========================================================================================
    {
        std::cout << "\n[STAGE 0] Verifying 3 Wave-2B planted controls..." << std::endl;
        // 0A: Plant-T2 V-DELETE threshold verification
        TierBundle p2 = load_tier_json("plant_tier2_vdelete.json");
        std::ifstream fc1("running_keys_gp.bin", std::ios::binary);
        std::vector<uint8_t> c1((std::istreambuf_iterator<char>(fc1)), std::istreambuf_iterator<char>());
        std::vector<CandB> top_p2;
        int lim_p2 = std::min<int>((int)c1.size() - 1000, 120000);
        #pragma omp parallel
        {
            std::vector<CandB> loc;
            #pragma omp for schedule(static, 2048)
            for (int off = 0; off < lim_p2; off++) {
                if (c1[off] >= 29 || c1[off + 64] >= 29) continue;
                float sc = banded_vdelete_screen_w2(p2.C.data(), 44, c1.data() + off, 96, 0, lm);
                if (sc > -50.0f) push_topb(loc, {sc, 10, off, 0, 0}, 8);
            }
            #pragma omp critical
            for (const auto &x : loc) push_topb(top_p2, x, 16);
        }
        std::sort(top_p2.begin(), top_p2.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
        std::cout << "  [PLANT-W2B-1 V-DELETE] top_off=" << top_p2[0].id1 << " top_sc44=" << top_p2[0].sc << std::endl;
        if (top_p2.empty() || top_p2[0].sc < -10.0f) { std::cerr << "V-DELETE screen failed!\n"; return 1; }

        // 0B: Keyed-Tableau (Quagmire III) Progressive Plant ("MYSTERY" + 3*j)
        TierBundle pq = load_tier_json("plant_w2b_quagprog.json");
        CandB best_q{-99.0f, 0, 0, 0, 1};
        #pragma omp parallel
        {
            CandB loc{-99.0f, 0, 0, 0, 1};
            uint8_t A[29], pos[29], Kbuf[40];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                const auto &w = dict[wi].idx;
                build_keyed_alphabet(w, A, pos);
                int p = (int)w.size();
                for (int s = 0; s < 29; s++) {
                    for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((pos[w[j % p]] + s * j) % 29);
                    float sc = fast_tableau_screen24(pq.C.data(), 24, Kbuf, 36, A, pos, 1, lm);
                    if (sc > loc.sc) loc = {sc, 1, wi, s, 1};
                }
            }
            #pragma omp critical
            if (loc.sc > best_q.sc) best_q = loc;
        }
        {
            uint8_t A[29], pos[29];
            const auto &w = dict[best_q.id1].idx;
            build_keyed_alphabet(w, A, pos);
            std::vector<uint8_t> Kf(pq.C.size() + 64);
            for (int j = 0; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((pos[w[j % w.size()]] + best_q.id2 * j) % 29);
            auto Pq = beam_decode_tableau_f(pq.C, Kf.data(), (int)Kf.size(), A, pos, 1, lm, -3.85f, 256);
            int al = 0, sl = -1;
            int vd = pq.check_all_alignments(Pq, al, sl);
            std::cout << "  [PLANT-W2B-2 Quagmire-Prog] word=" << dict[best_q.id1].word << " step=" << best_q.id2
                      << " sc=" << best_q.sc << " SHA-256 verdict=exit_" << vd << " blocks=" << al << std::endl;
            if (vd != 0) { std::cerr << "Quagmire-Prog plant failed!\n"; return 1; }
        }

        // 0C: ACA Ragbaby-29 Plant ("PILGRIMS" + init 5)
        TierBundle pr = load_tier_json("plant_w2b_ragbaby.json");
        auto pr_we = load_int_array_json("plant_w2b_ragbaby.json", "word_ends");
        std::vector<int> pr_we6(pr_we.begin(), pr_we.begin() + std::min<size_t>(7, pr_we.size()));
        CandB best_rag{-99.0f, 0, 0, 0, 1};
        #pragma omp parallel
        {
            CandB loc{-99.0f, 0, 0, 0, 1};
            uint8_t A[29], pos[29];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                build_keyed_alphabet(dict[wi].idx, A, pos);
                for (int init = 0; init < 29; init++) {
                    float sc = -99.0f;
                    decode_ragbaby_words(pr.C, pr_we6, A, pos, init, 1, 1, 1, lm, sc);
                    if (sc > loc.sc) loc = {sc, 2, wi, init, 1};
                }
            }
            #pragma omp critical
            if (loc.sc > best_rag.sc) best_rag = loc;
        }
        {
            uint8_t A[29], pos[29];
            build_keyed_alphabet(dict[best_rag.id1].idx, A, pos);
            float sc_full = 0.0f;
            auto Prag = decode_ragbaby_words(pr.C, pr_we, A, pos, best_rag.id2, 1, 1, 1, lm, sc_full);
            int al = 0, sl = -1;
            int vd = pr.check_all_alignments(Prag, al, sl);
            std::cout << "  [PLANT-W2B-3 Ragbaby-29] word=" << dict[best_rag.id1].word << " init=" << best_rag.id2
                      << " sc=" << sc_full << " SHA-256 verdict=exit_" << vd << " blocks=" << al << std::endl;
            if (vd != 0) { std::cerr << "Ragbaby-29 plant failed!\n"; return 1; }
        }
        std::cout << "  ALL 3 WAVE-2B SYNTHETIC CONTROLS PASSED 100%!" << std::endl;
    }

    TierBundle tb2 = load_tier_json("tier2_bundle.json");
    TierBundle tb3 = load_tier_json("tier3_bundle.json");
    auto t3_word_ends = load_int_array_json("tier3_word_ends.json");

    // =========================================================================================
    // STAGE 1: FIXED TIER 2 V-DELETE SWEEP (37.3M Wave-2 Fwd x 3 modes + 80.8M Rev + 65k Dict)
    // =========================================================================================
    auto ts1 = std::chrono::steady_clock::now();
    std::vector<uint8_t> w2_corp, rev_corp;
    {
        std::ifstream f2("running_keys_wave2_gp.bin", std::ios::binary);
        w2_corp.assign(std::istreambuf_iterator<char>(f2), std::istreambuf_iterator<char>());
        std::ifstream f1("running_keys_gp.bin", std::ios::binary);
        std::vector<uint8_t> w1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
        rev_corp.reserve(w2_corp.size() + w1.size());
        rev_corp.insert(rev_corp.end(), w2_corp.rbegin(), w2_corp.rend());
        rev_corp.insert(rev_corp.end(), w1.rbegin(), w1.rend());
    }
    std::vector<CandB> top_t2_fwd, top_t2_rev, top_t2_dict;
    int max_w2 = (int)w2_corp.size() - 2800;
    // Mode 0 (P = C - K) is mathematically proven by chi2 vs f_P+f_P = 23.26, plus check two-window replication!
    #pragma omp parallel
    {
        std::vector<CandB> loc;
        #pragma omp for schedule(dynamic, 32768)
        for (int off = 0; off < max_w2; off++) {
            if (w2_corp[off] >= 29 || w2_corp[off + 64] >= 29) continue;
            float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, w2_corp.data() + off, 96, 0, lm);
            if (sc > -50.0f) push_topb(loc, {sc, 10, off, 0, 0}, 32);
        }
        #pragma omp critical
        for (const auto &x : loc) push_topb(top_t2_fwd, x, 160);
    }
    int max_rev = (int)rev_corp.size() - 2800;
    #pragma omp parallel
    {
        std::vector<CandB> loc;
        #pragma omp for schedule(dynamic, 32768)
        for (int off = 0; off < max_rev; off++) {
            if (rev_corp[off] >= 29 || rev_corp[off + 64] >= 29) continue;
            float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, rev_corp.data() + off, 96, 0, lm);
            if (sc > -50.0f) push_topb(loc, {sc, 11, off, 0, 0}, 32);
        }
        #pragma omp critical
        for (const auto &x : loc) push_topb(top_t2_rev, x, 120);
    }
    #pragma omp parallel
    {
        std::vector<CandB> loc;
        uint8_t Kbuf[110];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            const auto &w = dict[wi].idx;
            int p = (int)w.size();
            int ph_lim = (wi < 15000) ? p : 1;
            for (int ph = 0; ph < ph_lim; ph++) {
                for (int j = 0; j < 100; j++) Kbuf[j] = w[(j + ph) % p];
                float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, Kbuf, 100, 0, lm);
                if (sc > -50.0f) push_topb(loc, {sc, 12, wi, ph, 0}, 24);
            }
        }
        #pragma omp critical
        for (const auto &x : loc) push_topb(top_t2_dict, x, 120);
    }

    std::sort(top_t2_fwd.begin(), top_t2_fwd.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    std::sort(top_t2_rev.begin(), top_t2_rev.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    std::sort(top_t2_dict.begin(), top_t2_dict.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });

    // Escalate top Tier 2 candidates to full 1897-rune beam_decode_vdelete_full_w2!
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < (int)top_t2_fwd.size(); i++) {
        int off = top_t2_fwd[i].id1;
        auto P = beam_decode_vdelete_full_w2(tb2.C, w2_corp.data() + off, (int)w2_corp.size() - off, 0, lm, 384);
        int al = 0, sl = -1;
        int vd = tb2.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) {
            std::lock_guard<std::mutex> lk(io_mtx);
            int hid = ++hits;
            std::cout << "\n[!!! TIER 2 V-DELETE HIT !!!] w2_off=" << off << " verdict=exit_" << vd << " blocks=" << al << std::endl;
            save_hit_b("HIT_W2B_T2_FWD_" + std::to_string(hid), P, "T2_W2_FWD_off" + std::to_string(off), vd, al, sl);
        }
    }
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < (int)top_t2_rev.size(); i++) {
        int off = top_t2_rev[i].id1;
        auto P = beam_decode_vdelete_full_w2(tb2.C, rev_corp.data() + off, (int)rev_corp.size() - off, 0, lm, 384);
        int al = 0, sl = -1;
        int vd = tb2.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) {
            std::lock_guard<std::mutex> lk(io_mtx);
            int hid = ++hits;
            std::cout << "\n[!!! TIER 2 REV V-DELETE HIT !!!] rev_off=" << off << " verdict=exit_" << vd << " blocks=" << al << std::endl;
            save_hit_b("HIT_W2B_T2_REV_" + std::to_string(hid), P, "T2_REV_off" + std::to_string(off), vd, al, sl);
        }
    }
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < (int)top_t2_dict.size(); i++) {
        const auto &w = dict[top_t2_dict[i].id1].idx;
        int ph = top_t2_dict[i].id2, p = (int)w.size();
        std::vector<uint8_t> Kd(3000);
        for (int j = 0; j < 3000; j++) Kd[j] = w[(j + ph) % p];
        auto P = beam_decode_vdelete_full_w2(tb2.C, Kd.data(), 3000, 0, lm, 384);
        int al = 0, sl = -1;
        int vd = tb2.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) {
            std::lock_guard<std::mutex> lk(io_mtx);
            int hid = ++hits;
            std::cout << "\n[!!! TIER 2 DICT V-DELETE HIT !!!] word=" << dict[top_t2_dict[i].id1].word << " verdict=exit_" << vd << std::endl;
            save_hit_b("HIT_W2B_T2_DICT_" + std::to_string(hid), P, "T2_DICT_" + dict[top_t2_dict[i].id1].word, vd, al, sl);
        }
    }
    // Save real top 30 Tier-2 offsets for Carcey 4-gram c11_beam_hidden_rev2.py check!
    {
        std::ofstream fj("wave2b_top_t2_candidates.json");
        fj << "{\n  \"fwd_wave2\": [\n";
        for (size_t i = 0; i < std::min<size_t>(30, top_t2_fwd.size()); i++) {
            fj << "    {\"offset\": " << top_t2_fwd[i].id1 << ", \"sc44\": " << top_t2_fwd[i].sc << "}"
               << (i + 1 < std::min<size_t>(30, top_t2_fwd.size()) ? "," : "") << "\n";
        }
        fj << "  ],\n  \"dict_periodic\": [\n";
        for (size_t i = 0; i < std::min<size_t>(20, top_t2_dict.size()); i++) {
            fj << "    {\"word\": \"" << dict[top_t2_dict[i].id1].word << "\", \"phase\": " << top_t2_dict[i].id2
               << ", \"sc44\": " << top_t2_dict[i].sc << "}"
               << (i + 1 < std::min<size_t>(20, top_t2_dict.size()) ? "," : "") << "\n";
        }
        fj << "  ]\n}\n";
    }
    double dt_s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts1).count();
    std::cout << "[STAGE 1 DONE] Fixed Tier 2 V-DELETE (37.3M fwd + 80.8M rev + 65k dict) in " << dt_s1
              << "s (top_fwd=" << top_t2_fwd[0].sc << ", top_rev=" << top_t2_rev[0].sc << ", top_dict=" << top_t2_dict[0].sc << ")" << std::endl;

    // =========================================================================================
    // STAGE 2: TIER 3 — Keyed-Tableau (Kryptos / Quagmire III) Periodic, Progressive, ACA-Prog, & Running-Sum (65k Dict)
    // =========================================================================================
    auto ts2 = std::chrono::steady_clock::now();
    std::vector<CandB> top_quag;
    long long quag_evals = 0;
    #pragma omp parallel reduction(+:quag_evals)
    {
        std::vector<CandB> loc;
        uint8_t A[29], pos[29], Kbuf[40];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            const auto &w = dict[wi].idx;
            build_keyed_alphabet(w, A, pos);
            int p = (int)w.size();
            int ph_lim = (wi < 20000) ? p : 1;
            for (int ph = 0; ph < ph_lim; ph++) {
                // Per-rune progressive (s=0 is pure Quagmire III!) & ACA per-period progressive
                for (int s = 0; s < 29; s++) {
                    for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((pos[w[(j + ph) % p]] + s * j) % 29);
                    for (int b_sign : {1, -1}) {
                        float sc = fast_tableau_screen24(tb3.C.data(), 24, Kbuf, 36, A, pos, b_sign, lm);
                        quag_evals++;
                        if (sc > -50.0f) push_topb(loc, {sc, 1, wi, ph * 29 + s, b_sign}, 32);
                    }
                    if (s > 0 && wi < 25000) {
                        for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((pos[w[(j + ph) % p]] + s * (j / p)) % 29);
                        for (int b_sign : {1, -1}) {
                            float sc = fast_tableau_screen24(tb3.C.data(), 24, Kbuf, 36, A, pos, b_sign, lm);
                            quag_evals++;
                            if (sc > -50.0f) push_topb(loc, {sc, 2, wi, ph * 29 + s, b_sign}, 32);
                        }
                    }
                }
                // Keyed-Tableau Running-Sum
                Kbuf[0] = pos[w[ph]];
                for (int j = 1; j < 36; j++) Kbuf[j] = (uint8_t)((Kbuf[j - 1] + pos[w[(j + ph) % p]]) % 29);
                for (int b_sign : {1, -1}) {
                    float sc = fast_tableau_screen24(tb3.C.data(), 24, Kbuf, 36, A, pos, b_sign, lm);
                    quag_evals++;
                    if (sc > -50.0f) push_topb(loc, {sc, 3, wi, ph, b_sign}, 32);
                }
            }
        }
        #pragma omp critical
        for (const auto &x : loc) push_topb(top_quag, x, 240);
    }
    std::sort(top_quag.begin(), top_quag.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)top_quag.size(); i++) {
        uint8_t A[29], pos[29];
        const auto &w = dict[top_quag[i].id1].idx;
        build_keyed_alphabet(w, A, pos);
        int p = (int)w.size();
        std::vector<uint8_t> Kf(tb3.C.size() + 128);
        if (top_quag[i].kind == 1) {
            int ph = top_quag[i].id2 / 29, s = top_quag[i].id2 % 29;
            for (int j = 0; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((pos[w[(j + ph) % p]] + s * j) % 29);
        } else if (top_quag[i].kind == 2) {
            int ph = top_quag[i].id2 / 29, s = top_quag[i].id2 % 29;
            for (int j = 0; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((pos[w[(j + ph) % p]] + s * (j / p)) % 29);
        } else {
            int ph = top_quag[i].id2;
            Kf[0] = pos[w[ph]];
            for (int j = 1; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((Kf[j - 1] + pos[w[(j + ph) % p]]) % 29);
        }
        for (float fp : {-3.85f, -2.65f}) {
            auto P = beam_decode_tableau_f(tb3.C, Kf.data(), (int)Kf.size(), A, pos, top_quag[i].id3, lm, fp, 256);
            int al = 0, sl = -1;
            int vd = tb3.check_all_alignments(P, al, sl);
            if (vd == 0 || vd == 2) {
                std::lock_guard<std::mutex> lk(io_mtx);
                int hid = ++hits;
                std::cout << "\n[!!! QUAGMIRE/TABLEAU HIT !!!] word=" << dict[top_quag[i].id1].word
                          << " kind=" << top_quag[i].kind << " verdict=exit_" << vd << " blocks=" << al << std::endl;
                save_hit_b("HIT_W2B_QUAG_" + std::to_string(hid), P, "QUAG_" + dict[top_quag[i].id1].word, vd, al, sl);
            }
        }
    }
    double dt_s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts2).count();
    std::cout << "[STAGE 2 DONE] Tier 3 Keyed-Tableau Quagmire III / Progressive / RunSum: " << quag_evals
              << " streams in " << dt_s2 << "s (top_sc=" << top_quag[0].sc << ")" << std::endl;

    // =========================================================================================
    // STAGE 3: TIER 3 — ACA Ragbaby-29 (65k Dict x 29 Inits x 4 Directions x {Vig, Beau})
    // =========================================================================================
    auto ts3 = std::chrono::steady_clock::now();
    std::vector<int> t3_we7(t3_word_ends.begin(), t3_word_ends.begin() + std::min<size_t>(7, t3_word_ends.size()));
    std::vector<CandB> top_rag;
    long long rag_evals = 0;
    static constexpr int DIRS[4][2] = {{1, 1}, {1, 28}, {28, 1}, {0, 1}};
    #pragma omp parallel reduction(+:rag_evals)
    {
        std::vector<CandB> loc;
        uint8_t A[29], pos[29];
        #pragma omp for schedule(dynamic, 64)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            build_keyed_alphabet(dict[wi].idx, A, pos);
            int dir_lim = (wi < 12000) ? 4 : 1;
            for (int di = 0; di < dir_lim; di++) {
                for (int init = 0; init < 29; init++) {
                    for (int b_sign : {1, -1}) {
                        float sc = -99.0f;
                        decode_ragbaby_words(tb3.C, t3_we7, A, pos, init, DIRS[di][0], DIRS[di][1], b_sign, lm, sc);
                        rag_evals++;
                        if (sc > -50.0f) push_topb(loc, {sc, di, wi, init, b_sign}, 24);
                    }
                }
            }
        }
        #pragma omp critical
        for (const auto &x : loc) push_topb(top_rag, x, 200);
    }
    std::sort(top_rag.begin(), top_rag.end(), [](const CandB &a, const CandB &b) { return a.sc > b.sc; });
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)top_rag.size(); i++) {
        uint8_t A[29], pos[29];
        build_keyed_alphabet(dict[top_rag[i].id1].idx, A, pos);
        int di = top_rag[i].kind;
        float scf = 0.0f;
        auto P = decode_ragbaby_words(tb3.C, t3_word_ends, A, pos, top_rag[i].id2, DIRS[di][0], DIRS[di][1], top_rag[i].id3, lm, scf);
        int al = 0, sl = -1;
        int vd = tb3.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) {
            std::lock_guard<std::mutex> lk(io_mtx);
            int hid = ++hits;
            std::cout << "\n[!!! RAGBABY-29 HIT !!!] word=" << dict[top_rag[i].id1].word << " verdict=exit_" << vd << std::endl;
            save_hit_b("HIT_W2B_RAGBABY_" + std::to_string(hid), P, "RAGBABY_" + dict[top_rag[i].id1].word, vd, al, sl);
        }
    }
    double dt_s3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts3).count();
    std::cout << "[STAGE 3 DONE] Tier 3 ACA Ragbaby-29: " << rag_evals << " streams in " << dt_s3
              << "s (top_sc=" << top_rag[0].sc << ")" << std::endl;

    // =========================================================================================
    // STAGE 4: TIER 3 — Word-Gematria-Prime-Sum Shift & Multiplicative-Keyword F_29 Vigenere
    // =========================================================================================
    auto ts4 = std::chrono::steady_clock::now();
    static constexpr int GP_P[29] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109};
    static constexpr int INV29[29] = {0,1,15,10,22,6,5,25,11,13,3,8,17,9,27,2,20,12,21,26,16,18,4,24,23,7,19,14,28};
    long long s4_evals = 0;
    float s4_best = -99.0f;

    // Precompute cumulative ciphertext word-gematria-prime sum at each rune position!
    std::vector<int> c_wgem_at(tb3.C.size(), 0);
    {
        int cur_sum = 0, st = 0;
        for (int we : t3_word_ends) {
            int en = std::min<int>(we, (int)tb3.C.size());
            for (int t = st; t < en; t++) c_wgem_at[t] = cur_sum % 29;
            int wsum = 0;
            for (int t = st; t < en; t++) if (tb3.C[t] != 0) wsum += GP_P[tb3.C[t]];
            cur_sum += wsum;
            st = en;
        }
    }
    #pragma omp parallel reduction(+:s4_evals)
    {
        float loc_best = -99.0f;
        #pragma omp for schedule(dynamic, 64)
        for (int wi = 0; wi < std::min<int>(30000, (int)dict.size()); wi++) {
            const auto &w = dict[wi].idx;
            int p = (int)w.size();
            // 4a: Multiplicative F_29: c = (a_j * p_t + b_j) % 29 => p_t = inv[a_j] * (c - b_j) % 29
            for (int s = 0; s < 29; s++) {
                float sc = 0.0f;
                uint8_t lp1 = 255, lp2 = 255;
                for (int t = 0; t < 24; t++) {
                    int aj = (w[t % p] % 28) + 1;
                    int bj = (w[(t + 1) % p] + s * t) % 29;
                    uint8_t pv = (uint8_t)mod29_w2(INV29[aj] * ((int)tb3.C[t] - bj));
                    sc += (lp2 == 255) ? lm.uni[pv] : ((lp1 == 255) ? lm.bi[lp2][pv] : lm.tri[lp1][lp2][pv]);
                    lp1 = lp2; lp2 = pv;
                }
                sc /= 24.0f;
                s4_evals++;
                if (sc > loc_best) loc_best = sc;
            }
            // 4b: Ciphertext-Word-Gematria-Sum + Keyword
            {
                std::vector<uint8_t> Kw(48);
                for (int j = 0; j < 40; j++) Kw[j] = (uint8_t)((w[j % p] + c_wgem_at[std::min<int>(j, (int)tb3.C.size()-1)]) % 29);
                float sc = fast_coin_screen24(tb3.C.data(), 24, Kw.data(), 40, 1, 1, lm);
                s4_evals++;
                if (sc > loc_best) loc_best = sc;
                if (sc > -2.70f) {
                    std::vector<uint8_t> Kf(tb3.C.size() + 64);
                    for (int j = 0; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((w[j % p] + c_wgem_at[std::min<int>(j, (int)tb3.C.size()-1)]) % 29);
                    auto P = beam_decode_coin_f(tb3.C, Kf.data(), (int)Kf.size(), 1, 1, lm, -3.85f, 256);
                    int al = 0, sl = -1;
                    int vd = tb3.check_all_alignments(P, al, sl);
                    if (vd == 0 || vd == 2) {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        int hid = ++hits;
                        save_hit_b("HIT_W2B_WGEM_" + std::to_string(hid), P, "WGEM_" + dict[wi].word, vd, al, sl);
                    }
                }
            }
        }
        #pragma omp critical
        if (loc_best > s4_best) s4_best = loc_best;
    }
    double dt_s4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts4).count();
    std::cout << "[STAGE 4 DONE] Tier 3 Word-Gematria & Multiplicative F_29: " << s4_evals
              << " streams in " << dt_s4 << "s (top_sc=" << s4_best << ")" << std::endl;

    double dt_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
    std::ofstream rep("c20_32core_wave2b_report.json");
    rep << "{\n"
        << "  \"elapsed_sec\": " << dt_all << ",\n"
        << "  \"planted_controls_passed\": 3,\n"
        << "  \"sha256_hits_found\": " << hits.load() << ",\n"
        << "  \"tier2_w2_fwd_top_sc44\": " << top_t2_fwd[0].sc << ",\n"
        << "  \"tier2_rev_top_sc44\": " << top_t2_rev[0].sc << ",\n"
        << "  \"tier2_dict_top_sc44\": " << top_t2_dict[0].sc << ",\n"
        << "  \"tier3_quagmire_streams\": " << quag_evals << ",\n"
        << "  \"tier3_quagmire_top_sc24\": " << top_quag[0].sc << ",\n"
        << "  \"tier3_ragbaby_streams\": " << rag_evals << ",\n"
        << "  \"tier3_ragbaby_top_sc\": " << top_rag[0].sc << ",\n"
        << "  \"tier3_wgem_mult_streams\": " << s4_evals << ",\n"
        << "  \"tier3_wgem_mult_top_sc\": " << s4_best << "\n"
        << "}\n";
    std::cout << "\n=== C20 WAVE-2B COMPLETE in " << dt_all << "s (SHA-256 hits=" << hits.load() << ") ===" << std::endl;
    return 0;
}
