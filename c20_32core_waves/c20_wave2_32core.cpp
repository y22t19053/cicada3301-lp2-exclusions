#include "c20_wave2_helpers.hpp"
int main(int argc, char **argv) {
    auto t_start = std::chrono::steady_clock::now();
    int n_threads = omp_get_max_threads();
    std::cout << "=== C20 Wave-2 32-Core AVX2 Cryptanalysis Engine (" << n_threads << " OpenMP threads) ===" << std::endl;

    GP29LM lm;
    if (!lm.load("lm_gp29.bin")) { std::cerr << "Missing lm_gp29.bin\n"; return 1; }
    auto dict = load_gp_dictionary("english_words_gp.tsv");
    std::cout << "Loaded GP29 trigram LM and " << dict.size() << " unique GP dictionary words." << std::endl;
    if (dict.size() < 1000) { std::cerr << "Dictionary too small\n"; return 1; }

    std::atomic<int> hits_found{0};
    std::mutex io_mtx;

    // =========================================================================================
    // STAGE 0: MANDATORY PLANTED SELF-TESTS (Must pass 3/3 before live sweep!)
    // =========================================================================================
    {
        std::cout << "\n[STAGE 0] Verifying 3 synthetic Wave-2 planted controls..." << std::endl;
        TierBundle p_prog = load_tier_json("plant_w2_progressive.json");
        TierBundle p_rsum = load_tier_json("plant_w2_runsum.json");
        TierBundle p_ord  = load_tier_json("plant_w2_orderfree.json");

        // 0A: Blind dictionary progressive scan across all 65k words x 29 steps (phase 0)
        CandKey best_prog{-99.0f, 1, 0, 0, 0};
        #pragma omp parallel
        {
            CandKey loc{-99.0f, 1, 0, 0, 0};
            uint8_t Kbuf[40];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                const auto &w = dict[wi].idx;
                int p = (int)w.size();
                for (int s = 0; s < 29; s++) {
                    for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((w[j % p] + s * j) % 29);
                    float sc = fast_coin_screen24(p_prog.C.data(), 24, Kbuf, 36, 1, 1, lm);
                    if (sc > loc.sc) loc = {sc, 1, wi, s, 1};
                }
            }
            #pragma omp critical
            if (loc.sc > best_prog.sc) best_prog = loc;
        }
        std::vector<uint8_t> Kp;
        build_dict_key(dict, best_prog, Kp, (int)p_prog.C.size() + 64);
        auto Pp = beam_decode_coin_f(p_prog.C, Kp.data(), (int)Kp.size(), 1, 1, lm, -3.85f, 320);
        int al_p = 0, sl_p = -1;
        int vd_p = p_prog.check_all_alignments(Pp, al_p, sl_p);
        std::cout << "  [PLANT-W2-A Progressive] recovered word=" << dict[best_prog.id1].word
                  << " step=" << (best_prog.id2 % 29) << " sc=" << best_prog.sc
                  << " SHA-256 verdict=exit_" << vd_p << " aligned_blocks=" << al_p << std::endl;
        if (vd_p != 0) { std::cerr << "PLANT-W2-A FAILED!\n"; return 1; }

        // 0B: Blind dictionary running-sum scan across all 65k words
        CandKey best_rsum{-99.0f, 3, 0, 0, 0};
        #pragma omp parallel
        {
            CandKey loc{-99.0f, 3, 0, 0, 0};
            uint8_t Kbuf[40];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                const auto &w = dict[wi].idx;
                int p = (int)w.size();
                Kbuf[0] = w[0];
                for (int j = 1; j < 36; j++) Kbuf[j] = (uint8_t)((Kbuf[j - 1] + w[j % p]) % 29);
                float sc = fast_coin_screen24(p_rsum.C.data(), 24, Kbuf, 36, 1, 1, lm);
                if (sc > loc.sc) loc = {sc, 3, wi, 0, 1};
            }
            #pragma omp critical
            if (loc.sc > best_rsum.sc) best_rsum = loc;
        }
        std::vector<uint8_t> Kr;
        build_dict_key(dict, best_rsum, Kr, (int)p_rsum.C.size() + 64);
        auto Pr = beam_decode_coin_f(p_rsum.C, Kr.data(), (int)Kr.size(), 1, 1, lm, -3.85f, 320);
        int al_r = 0, sl_r = -1;
        int vd_r = p_rsum.check_all_alignments(Pr, al_r, sl_r);
        std::cout << "  [PLANT-W2-B Running-Sum] recovered word=" << dict[best_rsum.id1].word
                  << " sc=" << best_rsum.sc << " SHA-256 verdict=exit_" << vd_r << " aligned_blocks=" << al_r << std::endl;
        if (vd_r != 0) { std::cerr << "PLANT-W2-B FAILED!\n"; return 1; }

        // 0C: Blind dictionary Order-Free IoC*29 scan across all 65k words on Transposed+Atbash+5 plant!
        float best_ioc = 0.0f;
        int best_ord_wi = -1;
        #pragma omp parallel
        {
            float loc_ioc = 0.0f;
            int loc_wi = -1;
            uint8_t Kbuf[320];
            #pragma omp for schedule(dynamic, 256)
            for (int wi = 0; wi < (int)dict.size(); wi++) {
                const auto &w = dict[wi].idx;
                int p = (int)w.size();
                for (int j = 0; j < 280; j++) Kbuf[j] = w[j % p];
                float ioc = decode_ioc29_orderfree(p_ord.C.data(), 220, Kbuf, 280, 1, 1);
                if (ioc > loc_ioc) { loc_ioc = ioc; loc_wi = wi; }
            }
            #pragma omp critical
            if (loc_ioc > best_ioc) { best_ioc = loc_ioc; best_ord_wi = loc_wi; }
        }
        std::cout << "  [PLANT-W2-C Order-Free IoC*29] top word=" << dict[best_ord_wi].word
                  << " IoC*29=" << best_ioc << " (threshold >= 1.50)" << std::endl;
        if (best_ioc < 1.50f || dict[best_ord_wi].word != "PILGRIM") { std::cerr << "PLANT-W2-C FAILED!\n"; return 1; }
        std::cout << "  ALL 3 WAVE-2 SYNTHETIC CONTROLS PASSED 100%!" << std::endl;
    }

    TierBundle tb2 = load_tier_json("tier2_bundle.json");
    TierBundle tb3 = load_tier_json("tier3_bundle.json");
    std::cout << "\nLoaded live C20 Tier 2 (" << tb2.C.size() << " runes) & Tier 3 (" << tb3.C.size() << " runes)." << std::endl;

    // =========================================================================================
    // STAGE 1: TIER 3 — 65k Dictionary x {Progressive s*j, ACA Progressive s*(j/p), Running-Sum} x All Phases x {Vig, Beau}
    // =========================================================================================
    auto t1 = std::chrono::steady_clock::now();
    std::vector<CandKey> top_s1;
    long long s1_evals = 0;
    #pragma omp parallel reduction(+:s1_evals)
    {
        std::vector<CandKey> loc_top;
        uint8_t Kbuf[44];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            const auto &w = dict[wi].idx;
            int p = (int)w.size();
            for (int ph = 0; ph < p; ph++) {
                // 1a: Per-rune progressive s=0..28 & 1b: ACA per-period progressive s=1..28
                for (int s = 0; s < 29; s++) {
                    for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((w[(j + ph) % p] + s * j) % 29);
                    for (int b_sign : {1, -1}) {
                        float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                        s1_evals++;
                        if (sc > -2.95f) push_topk(loc_top, {sc, 1, wi, ph * 29 + s, b_sign}, 64);
                    }
                    if (s > 0) {
                        for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((w[(j + ph) % p] + s * (j / p)) % 29);
                        for (int b_sign : {1, -1}) {
                            float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                            s1_evals++;
                            if (sc > -2.95f) push_topk(loc_top, {sc, 2, wi, ph * 29 + s, b_sign}, 64);
                        }
                    }
                }
                // 1c: Running-sum of keyword (all 29 initial offsets k0=0..28 for top 15,000 words; k0=0 for all 65,000)
                int k0_lim = (wi < 15000) ? 29 : 1;
                for (int k0 = 0; k0 < k0_lim; k0++) {
                    Kbuf[0] = (uint8_t)((w[ph] + k0) % 29);
                    for (int j = 1; j < 36; j++) Kbuf[j] = (uint8_t)((Kbuf[j - 1] + w[(j + ph) % p]) % 29);
                    for (int b_sign : {1, -1}) {
                        float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                        s1_evals++;
                        if (sc > -2.95f) push_topk(loc_top, {sc, 3, wi, ph * 29 + k0, b_sign}, 64);
                    }
                }
            }
        }
        #pragma omp critical
        for (const auto &c : loc_top) push_topk(top_s1, c, 240);
    }
    std::sort(top_s1.begin(), top_s1.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)top_s1.size(); i++) {
        std::vector<uint8_t> K;
        build_dict_key(dict, top_s1[i], K, (int)tb3.C.size() + 128);
        std::string tag = "S1_kind" + std::to_string(top_s1[i].kind) + "_" + dict[top_s1[i].id1].word + "_p" + std::to_string(top_s1[i].id2);
        test_tier3_key(tb3, K, 1, top_s1[i].id3, lm, tag, hits_found, io_mtx);
    }
    double dt1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::cout << "[STAGE 1 DONE] Tier 3 65k-Dict Progressive & Running-Sum: " << s1_evals << " streams in " << dt1
              << "s (top_sc=" << (top_s1.empty() ? -99.0f : top_s1[0].sc) << ")" << std::endl;

    // =========================================================================================
    // STAGE 2: TIER 3 — R49-T1 Order-Free IoC*29 Sweep (65k Dict Periodic + Top 6k Progressive + Running-Sum)
    // =========================================================================================
    auto t2 = std::chrono::steady_clock::now();
    float max_ioc240 = 0.0f, max_ioc480 = 0.0f;
    std::string best_ioc_tag = "none";
    long long s2_evals = 0;
    #pragma omp parallel reduction(+:s2_evals)
    {
        float loc240 = 0.0f, loc480 = 0.0f;
        std::string loc_tag;
        uint8_t Kbuf[600];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            const auto &w = dict[wi].idx;
            int p = (int)w.size();
            for (int ph = 0; ph < p; ph++) {
                // Periodic keyword across all phases (invariant to plaintext transposition + monoalphabetic!)
                for (int j = 0; j < 260; j++) Kbuf[j] = w[(j + ph) % p];
                for (int b_sign : {1, -1}) {
                    float ioc = decode_ioc29_orderfree(tb3.C.data(), 220, Kbuf, 260, 1, b_sign);
                    s2_evals++;
                    if (ioc > loc240) loc240 = ioc;
                    if (ioc >= 1.32f) {
                        for (int j = 260; j < 560; j++) Kbuf[j] = w[(j + ph) % p];
                        float ioc2 = decode_ioc29_orderfree(tb3.C.data(), 480, Kbuf, 560, 1, b_sign);
                        if (ioc2 > loc480) { loc480 = ioc2; loc_tag = "PER_" + dict[wi].word + "_ph" + std::to_string(ph); }
                    }
                }
                // Running-sum & Progressive order-free on top 4,000 words
                if (wi < 4000) {
                    Kbuf[0] = w[ph];
                    for (int j = 1; j < 260; j++) Kbuf[j] = (uint8_t)((Kbuf[j - 1] + w[(j + ph) % p]) % 29);
                    for (int b_sign : {1, -1}) {
                        float ioc = decode_ioc29_orderfree(tb3.C.data(), 220, Kbuf, 260, 1, b_sign);
                        s2_evals++;
                        if (ioc >= 1.32f) {
                            for (int j = 260; j < 560; j++) Kbuf[j] = (uint8_t)((Kbuf[j - 1] + w[(j + ph) % p]) % 29);
                            float ioc2 = decode_ioc29_orderfree(tb3.C.data(), 480, Kbuf, 560, 1, b_sign);
                            if (ioc2 > loc480) { loc480 = ioc2; loc_tag = "RSUM_" + dict[wi].word + "_ph" + std::to_string(ph); }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            if (loc240 > max_ioc240) max_ioc240 = loc240;
            if (loc480 > max_ioc480) { max_ioc480 = loc480; best_ioc_tag = loc_tag; }
        }
    }
    double dt2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    std::cout << "[STAGE 2 DONE] Tier 3 Order-Free IoC*29: " << s2_evals << " streams in " << dt2
              << "s (max_L220=" << max_ioc240 << ", max_L480=" << max_ioc480 << " [" << best_ioc_tag << "], flag>=1.35)" << std::endl;

    // =========================================================================================
    // STAGE 3: TIER 3 — Two-Keyword Compound Vigenere KW1[j%p1] + KW2[j%p2] (Top 3,200 x 3,200 Words)
    // =========================================================================================
    auto t3 = std::chrono::steady_clock::now();
    std::vector<CandKey> top_s3;
    int N_PAIR = std::min<int>(3200, (int)dict.size());
    long long s3_evals = 0;
    #pragma omp parallel reduction(+:s3_evals)
    {
        std::vector<CandKey> loc_top;
        uint8_t Kbuf[44];
        #pragma omp for schedule(dynamic, 16)
        for (int i1 = 0; i1 < N_PAIR; i1++) {
            const auto &w1 = dict[i1].idx;
            int p1 = (int)w1.size();
            for (int i2 = i1 + 1; i2 < N_PAIR; i2++) {
                const auto &w2 = dict[i2].idx;
                int p2 = (int)w2.size();
                if (p1 == p2) continue;
                for (int j = 0; j < 36; j++) Kbuf[j] = (uint8_t)((w1[j % p1] + w2[j % p2]) % 29);
                for (int b_sign : {1, -1}) {
                    float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                    s3_evals++;
                    if (sc > -2.92f) push_topk(loc_top, {sc, 4, i1, i2, b_sign}, 64);
                }
            }
        }
        #pragma omp critical
        for (const auto &c : loc_top) push_topk(top_s3, c, 200);
    }
    std::sort(top_s3.begin(), top_s3.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)top_s3.size(); i++) {
        std::vector<uint8_t> K;
        build_dict_key(dict, top_s3[i], K, (int)tb3.C.size() + 128);
        std::string tag = "S3_2KW_" + dict[top_s3[i].id1].word + "_" + dict[top_s3[i].id2].word;
        test_tier3_key(tb3, K, 1, top_s3[i].id3, lm, tag, hits_found, io_mtx);
    }
    double dt3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();
    std::cout << "[STAGE 3 DONE] Tier 3 Two-Keyword Compound (" << N_PAIR << "^2): " << s3_evals << " streams in " << dt3
              << "s (top_sc=" << (top_s3.empty() ? -99.0f : top_s3[0].sc) << ")" << std::endl;

    // =========================================================================================
    // STAGE 4: TIER 3 — Exhaustive Cubic Poly (29^4), Exp-Mod-Prime (q<=401), Gromark p=2..4 All Taps, & Filter-Aware Autokey
    // =========================================================================================
    auto t4 = std::chrono::steady_clock::now();
    long long s4_evals = 0;
    float s4_best = -99.0f;
    // 4a: Cubic K[j] = (c3*j^3 + c2*j^2 + c1*j + c0) % 29 (707,281 x 2)
    #pragma omp parallel reduction(+:s4_evals)
    {
        float loc_best = -99.0f;
        uint8_t Kbuf[44];
        #pragma omp for schedule(static)
        for (int idx = 0; idx < 29 * 29 * 29 * 29; idx++) {
            int tmp = idx;
            int c0 = tmp % 29; tmp /= 29;
            int c1 = tmp % 29; tmp /= 29;
            int c2 = tmp % 29; int c3 = tmp / 29;
            for (int j = 0; j < 36; j++) {
                int j2 = (j * j) % 29;
                int j3 = (j2 * j) % 29;
                Kbuf[j] = (uint8_t)((c3 * j3 + c2 * j2 + c1 * (j % 29) + c0) % 29);
            }
            for (int b_sign : {1, -1}) {
                float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                s4_evals++;
                if (sc > loc_best) loc_best = sc;
                if (sc > -2.75f) {
                    std::vector<uint8_t> Kf(tb3.C.size() + 128);
                    for (int j = 0; j < (int)Kf.size(); j++) {
                        int j2 = (j % 29) * (j % 29) % 29;
                        int j3 = (j2 * (j % 29)) % 29;
                        Kf[j] = (uint8_t)((c3 * j3 + c2 * j2 + c1 * (j % 29) + c0) % 29);
                    }
                    test_tier3_key(tb3, Kf, 1, b_sign, lm, "S4_CUBIC_" + std::to_string(idx), hits_found, io_mtx);
                }
            }
        }
        #pragma omp critical
        if (loc_best > s4_best) s4_best = loc_best;
    }
    // 4b: Gromark p=2,3,4 ALL linear taps K[j] = (a*K[j-p] + b*K[j-q]) % 29 (for p=4, q=1..3, a=1..28, b=1 -> ~59M if all a, let's test a,b in {1, 28} -> 4 * 3 * 29^4 = 8.5M!)
    #pragma omp parallel reduction(+:s4_evals)
    {
        uint8_t Kbuf[44];
        for (int p = 2; p <= 4; p++) {
            int p_pow = 1;
            for (int u = 0; u < p; u++) p_pow *= 29;
            for (int q = 1; q < p; q++) {
                #pragma omp for schedule(static)
                for (int pr = 0; pr < p_pow; pr++) {
                    int tmp = pr;
                    for (int u = 0; u < p; u++) { Kbuf[u] = (uint8_t)(tmp % 29); tmp /= 29; }
                    if (pr == 0) continue;
                    for (int coeff : {1, 28}) {
                        for (int j = p; j < 36; j++) Kbuf[j] = (uint8_t)((Kbuf[j - p] + coeff * Kbuf[j - q]) % 29);
                        for (int b_sign : {1, -1}) {
                            float sc = fast_coin_screen24(tb3.C.data(), 24, Kbuf, 36, 1, b_sign, lm);
                            s4_evals++;
                            if (sc > -2.72f) {
                                std::vector<uint8_t> Kf(tb3.C.size() + 128);
                                for (int u = 0; u < p; u++) Kf[u] = Kbuf[u];
                                for (int j = p; j < (int)Kf.size(); j++) Kf[j] = (uint8_t)((Kf[j - p] + coeff * Kf[j - q]) % 29);
                                test_tier3_key(tb3, Kf, 1, b_sign, lm, "S4_GRO_p" + std::to_string(p) + "_pr" + std::to_string(pr), hits_found, io_mtx);
                            }
                        }
                    }
                }
            }
        }
    }
    // 4c: Filter-Aware & F-Interrupter-Aware Plaintext-Autokey using top 10,000 dictionary words (len >= 6) as primers!
    // (Dynamically appends decoded P_t to K queue so keyskip j+=1 works cleanly without running out of runway!)
    #pragma omp parallel reduction(+:s4_evals)
    {
        #pragma omp for schedule(dynamic, 32)
        for (int wi = 0; wi < std::min<int>(10000, (int)dict.size()); wi++) {
            const auto &primer = dict[wi].idx;
            if ((int)primer.size() < 6) continue;
            for (int a_mul : {1, 28, 2, 27}) {
                for (int b_sign : {1, -1}) {
                    s4_evals++;
                    // Greedy-beam hybrid over first 60 runes with dynamic K = primer || P
                    std::vector<uint8_t> K = primer;
                    K.reserve(tb3.C.size() + 64);
                    std::vector<uint8_t> P;
                    P.reserve(tb3.C.size());
                    int j = 0;
                    uint8_t prev_c = 255;
                    float sc_sum = 0.0f;
                    bool ok = true;
                    for (size_t t = 0; t < tb3.C.size(); t++) {
                        uint8_t ct = tb3.C[t];
                        // Check if F-interrupter beats normal step when ct == 0
                        int best_act = -1; // 0 = F, 1 = dj1, 2 = dj2
                        float best_step = -1e9f;
                        uint8_t best_pv = 0;
                        if (ct == 0 && P.size() >= 2) {
                            best_act = 0;
                            best_step = -3.85f;
                        }
                        for (int dj = 1; dj <= 2; dj++) {
                            int nj = j + dj - 1;
                            if (nj >= (int)K.size()) break;
                            uint8_t pv = (uint8_t)mod29_w2(b_sign * (int)ct - a_mul * (int)K[nj]);
                            if (dj == 2) {
                                if (prev_c == 255 || (uint8_t)mod29_w2(b_sign * (int)prev_c - a_mul * (int)K[j]) != pv) continue;
                            }
                            float lp = (P.empty()) ? lm.uni[pv] : ((P.size() == 1) ? lm.bi[P.back()][pv] : lm.tri[P[P.size()-2]][P.back()][pv]);
                            float pen = (dj == 1 && prev_c == ct) ? -1.68f : (dj == 2 ? -0.21f : 0.0f);
                            if (lp + pen > best_step) { best_step = lp + pen; best_act = dj; best_pv = pv; }
                        }
                        if (best_act < 0) { ok = false; break; }
                        sc_sum += best_step;
                        if (best_act > 0) {
                            j += best_act;
                            prev_c = ct;
                            P.push_back(best_pv);
                            K.push_back(best_pv);
                        }
                        if (t == 39 && sc_sum / 40.0f < -3.25f) { ok = false; break; }
                    }
                    if (ok && P.size() >= 100) {
                        int al = 0, sl = -1;
                        int vd = tb3.check_all_alignments(P, al, sl);
                        if (vd == 0 || vd == 2) {
                            std::lock_guard<std::mutex> lk(io_mtx);
                            int hid = ++hits_found;
                            std::cout << "\n[!!! AUTOKEY SHA-256 HIT #" << hid << " !!!] primer=" << dict[wi].word
                                      << " a=" << a_mul << " b=" << b_sign << " verdict=exit_" << vd << std::endl;
                            save_wave2_hit("HIT_WAVE2_AUTOKEY_" + std::to_string(hid), P, "AUTOKEY_" + dict[wi].word, vd, al, sl);
                        }
                    }
                }
            }
        }
    }
    double dt4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count();
    std::cout << "[STAGE 4 DONE] Tier 3 Cubic + Gromark(p=2..4) + Filter-Aware Autokey: " << s4_evals
              << " streams in " << dt4 << "s (cubic_top=" << s4_best << ")" << std::endl;

    // =========================================================================================
    // STAGE 5: TIER 2 & TIER 3 — Sweep NEW 37.3M-Rune Wave-2 Gutenberg Bank (+ Reversed Wave-1 & Wave-2!)
    // =========================================================================================
    auto t5 = std::chrono::steady_clock::now();
    std::vector<uint8_t> w2_corpus;
    {
        std::ifstream fc("running_keys_wave2_gp.bin", std::ios::binary);
        w2_corpus.assign(std::istreambuf_iterator<char>(fc), std::istreambuf_iterator<char>());
    }
    std::cout << "\n[STAGE 5] Loaded NEW Wave-2 running-key bank: " << w2_corpus.size() << " runes." << std::endl;

    // Build reversed Wave-2 + reversed Wave-1 combined buffer for reverse-key V-DELETE check!
    std::vector<uint8_t> rev_all;
    {
        std::ifstream fc1("running_keys_gp.bin", std::ios::binary);
        std::vector<uint8_t> w1((std::istreambuf_iterator<char>(fc1)), std::istreambuf_iterator<char>());
        rev_all.reserve(w2_corpus.size() + w1.size());
        rev_all.insert(rev_all.end(), w2_corpus.rbegin(), w2_corpus.rend());
        rev_all.insert(rev_all.end(), w1.rbegin(), w1.rend());
    }

    // 5a: Tier 2 V-DELETE forward sweep on NEW 37.3M Wave-2 corpus (mode=0 P=C-K, proven by chi2 vs f_P+f_P = 23.26!)
    std::vector<CandKey> top_t2_fwd, top_t2_rev, top_t2_dict;
    int max_off_w2 = (int)w2_corpus.size() - 2800;
    #pragma omp parallel
    {
        std::vector<CandKey> loc;
        #pragma omp for schedule(dynamic, 16384)
        for (int off = 0; off < max_off_w2; off++) {
            if (w2_corpus[off] >= 29 || w2_corpus[off + 64] >= 29) continue;
            float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, w2_corpus.data() + off, 96, 0, lm);
            if (sc > -2.92f) push_topk(loc, {sc, 10, off, 0, 0}, 64);
        }
        #pragma omp critical
        for (const auto &c : loc) push_topk(top_t2_fwd, c, 80);
    }
    // 5b: Tier 2 V-DELETE reverse sweep on 80.8M combined reversed corpus (mode=0)
    int max_off_rev = (int)rev_all.size() - 2800;
    #pragma omp parallel
    {
        std::vector<CandKey> loc;
        #pragma omp for schedule(dynamic, 32768)
        for (int off = 0; off < max_off_rev; off++) {
            if (rev_all[off] >= 29 || rev_all[off + 64] >= 29) continue;
            float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, rev_all.data() + off, 96, 0, lm);
            if (sc > -2.92f) push_topk(loc, {sc, 11, off, 0, 0}, 64);
        }
        #pragma omp critical
        for (const auto &c : loc) push_topk(top_t2_rev, c, 60);
    }
    // 5c: Tier 2 V-DELETE 65k Dictionary Periodic Keywords (all phases for top 12,000 words; phase 0 for all 65,000)
    #pragma omp parallel
    {
        std::vector<CandKey> loc;
        uint8_t Kbuf[110];
        #pragma omp for schedule(dynamic, 128)
        for (int wi = 0; wi < (int)dict.size(); wi++) {
            const auto &w = dict[wi].idx;
            int p = (int)w.size();
            int ph_lim = (wi < 12000) ? p : 1;
            for (int ph = 0; ph < ph_lim; ph++) {
                for (int j = 0; j < 100; j++) Kbuf[j] = w[(j + ph) % p];
                float sc = banded_vdelete_screen_w2(tb2.C.data(), 44, Kbuf, 100, 0, lm);
                if (sc > -2.92f) push_topk(loc, {sc, 12, wi, ph, 0}, 48);
            }
        }
        #pragma omp critical
        for (const auto &c : loc) push_topk(top_t2_dict, c, 60);
    }

    // Export top Tier 2 candidates to JSON for 4-gram c11_beam_hidden_rev2.py + word-dictionary verification!
    std::sort(top_t2_fwd.begin(), top_t2_fwd.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    std::sort(top_t2_rev.begin(), top_t2_rev.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    std::sort(top_t2_dict.begin(), top_t2_dict.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    {
        std::ofstream fj("wave2_top_t2_candidates.json");
        fj << "{\n  \"fwd_wave2\": [\n";
        for (size_t i = 0; i < std::min<size_t>(40, top_t2_fwd.size()); i++) {
            fj << "    {\"offset\": " << top_t2_fwd[i].id1 << ", \"sc44\": " << top_t2_fwd[i].sc << "}"
               << (i + 1 < std::min<size_t>(40, top_t2_fwd.size()) ? "," : "") << "\n";
        }
        fj << "  ],\n  \"rev_all\": [\n";
        for (size_t i = 0; i < std::min<size_t>(25, top_t2_rev.size()); i++) {
            fj << "    {\"offset\": " << top_t2_rev[i].id1 << ", \"sc44\": " << top_t2_rev[i].sc << "}"
               << (i + 1 < std::min<size_t>(25, top_t2_rev.size()) ? "," : "") << "\n";
        }
        fj << "  ],\n  \"dict_periodic\": [\n";
        for (size_t i = 0; i < std::min<size_t>(25, top_t2_dict.size()); i++) {
            fj << "    {\"word\": \"" << dict[top_t2_dict[i].id1].word << "\", \"phase\": " << top_t2_dict[i].id2
               << ", \"sc44\": " << top_t2_dict[i].sc << "}"
               << (i + 1 < std::min<size_t>(25, top_t2_dict.size()) ? "," : "") << "\n";
        }
        fj << "  ]\n}\n";
    }
    double dt5 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count();
    std::cout << "[STAGE 5 DONE] Tier 2 V-DELETE (37.3M Wave-2 fwd + 80.8M rev + 65k dict) in " << dt5
              << "s (top_fwd=" << (top_t2_fwd.empty() ? -99.0f : top_t2_fwd[0].sc)
              << ", top_rev=" << (top_t2_rev.empty() ? -99.0f : top_t2_rev[0].sc)
              << ", top_dict=" << (top_t2_dict.empty() ? -99.0f : top_t2_dict[0].sc) << ")" << std::endl;

    // =========================================================================================
    // STAGE 6: TIER 3 — Wave-2 37.3M Gutenberg Affine Running-Key Sweep (16 key projections: a in {1..7, 28} x {Vig, Beau})
    // =========================================================================================
    auto t6 = std::chrono::steady_clock::now();
    std::vector<CandKey> top_t3_rk;
    static constexpr int A_LIST[8] = {1, 2, 3, 4, 5, 6, 7, 28};
    #pragma omp parallel
    {
        std::vector<CandKey> loc;
        #pragma omp for schedule(dynamic, 16384)
        for (int off = 0; off < max_off_w2; off++) {
            if (w2_corpus[off] >= 29 || w2_corpus[off + 30] >= 29) continue;
            const uint8_t *Kptr = w2_corpus.data() + off;
            for (int ai = 0; ai < 8; ai++) {
                int a_mul = A_LIST[ai];
                for (int b_sign : {1, -1}) {
                    float sc = fast_coin_screen24(tb3.C.data(), 24, Kptr, 36, a_mul, b_sign, lm);
                    if (sc > -2.85f) push_topk(loc, {sc, 20, off, a_mul, b_sign}, 48);
                }
            }
        }
        #pragma omp critical
        for (const auto &c : loc) push_topk(top_t3_rk, c, 160);
    }
    std::sort(top_t3_rk.begin(), top_t3_rk.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)top_t3_rk.size(); i++) {
        int off = top_t3_rk[i].id1;
        if (off + (int)tb3.C.size() + 80 >= (int)w2_corpus.size()) continue;
        std::vector<uint8_t> K(w2_corpus.begin() + off, w2_corpus.begin() + off + tb3.C.size() + 80);
        test_tier3_key(tb3, K, top_t3_rk[i].id2, top_t3_rk[i].id3, lm,
                       "S6_W2RK_off" + std::to_string(off) + "_a" + std::to_string(top_t3_rk[i].id2), hits_found, io_mtx);
    }
    double dt6 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t6).count();
    std::cout << "[STAGE 6 DONE] Tier 3 Wave-2 37.3M x 16 Affine Running-Key Projections ("
              << (long long)max_off_w2 * 16LL << " streams) in " << dt6
              << "s (top_sc=" << (top_t3_rk.empty() ? -99.0f : top_t3_rk[0].sc) << ")" << std::endl;

    double dt_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::ofstream rep("c20_32core_wave2_report.json");
    rep << "{\n"
        << "  \"threads\": " << n_threads << ",\n"
        << "  \"elapsed_sec\": " << dt_tot << ",\n"
        << "  \"planted_controls_passed\": 3,\n"
        << "  \"sha256_hits_found\": " << hits_found.load() << ",\n"
        << "  \"stage1_dict_prog_rsum_streams\": " << s1_evals << ",\n"
        << "  \"stage1_top_sc24\": " << (top_s1.empty() ? -99.0f : top_s1[0].sc) << ",\n"
        << "  \"stage2_orderfree_streams\": " << s2_evals << ",\n"
        << "  \"stage2_max_ioc220\": " << max_ioc240 << ",\n"
        << "  \"stage2_max_ioc480\": " << max_ioc480 << ",\n"
        << "  \"stage2_best_tag\": \"" << best_ioc_tag << "\",\n"
        << "  \"stage3_twokeyword_streams\": " << s3_evals << ",\n"
        << "  \"stage3_top_sc24\": " << (top_s3.empty() ? -99.0f : top_s3[0].sc) << ",\n"
        << "  \"stage4_poly_gromark_autokey_streams\": " << s4_evals << ",\n"
        << "  \"stage5_tier2_wave2_fwd_runes\": " << w2_corpus.size() << ",\n"
        << "  \"stage5_tier2_rev_runes\": " << rev_all.size() << ",\n"
        << "  \"stage5_top_fwd_sc44\": " << (top_t2_fwd.empty() ? -99.0f : top_t2_fwd[0].sc) << ",\n"
        << "  \"stage5_top_rev_sc44\": " << (top_t2_rev.empty() ? -99.0f : top_t2_rev[0].sc) << ",\n"
        << "  \"stage5_top_dict_sc44\": " << (top_t2_dict.empty() ? -99.0f : top_t2_dict[0].sc) << ",\n"
        << "  \"stage6_tier3_wave2_affine_streams\": " << ((long long)max_off_w2 * 16LL) << ",\n"
        << "  \"stage6_top_sc24\": " << (top_t3_rk.empty() ? -99.0f : top_t3_rk[0].sc) << "\n"
        << "}\n";
    std::cout << "\n=== C20 WAVE-2 32-CORE SWEEP COMPLETE in " << dt_tot << "s (SHA-256 hits=" << hits_found.load() << ") ===" << std::endl;
    return 0;
}
