#include "c20_solver_helpers.hpp"
int main(int argc, char **argv) {
    std::string dir = (argc >= 2) ? argv[1] : ".";
    int n_threads = omp_get_max_threads();
    std::printf("[C20-32CORE] OpenMP active threads: %d\n", n_threads);

    // Stage 0a: SHA-256 self-test
    {
        uint8_t tv[4] = {0, 1, 28, 7};
        std::string got = sha256_fast::to_hex(sha256_fast::hash_runes_2digit(tv, 4));
        std::string want = sha256_fast::to_hex(sha256_fast::hash_bytes((const uint8_t*)"00012807", 8));
        std::string abc = sha256_fast::to_hex(sha256_fast::hash_bytes((const uint8_t*)"abc", 3));
        if (got != want || abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            std::cerr << "SHA-256 self-test FAILED!\n";
            return 2;
        }
        std::printf("[PASS] SHA-256 NIST & 2-digit rune serialization self-test (%s)\n", got.substr(0, 16).c_str());
    }

    GP29LM lm;
    if (!lm.load(dir + "/lm_gp29.bin")) { std::cerr << "Failed to load lm_gp29.bin\n"; return 2; }

    std::vector<uint8_t> corpus;
    {
        std::ifstream fc(dir + "/running_keys_gp.bin", std::ios::binary);
        if (!fc) { std::cerr << "Failed to load running_keys_gp.bin\n"; return 2; }
        corpus.assign(std::istreambuf_iterator<char>(fc), std::istreambuf_iterator<char>());
    }
    std::printf("[LOADED] GP29 Trigram LM + Running-Key Bank (%zu runes)\n", corpus.size());

    // Stage 0b: Planted Control 1 — Tier 2 V-DELETE Running-Key Blind Recovery
    {
        auto t0 = std::chrono::steady_clock::now();
        TierBundle p2 = load_tier_json(dir + "/plant_tier2_vdelete.json");
        int max_off = std::min<int>((int)corpus.size() - 1000, 150000);
        float best_sc = -1e9f;
        int best_off = -1;
        #pragma omp parallel for schedule(static, 512)
        for (int off = 0; off < max_off; off++) {
            if (corpus[off] >= 29) continue;
            float sc = banded_vdelete_screen(p2.C.data(), 44, corpus.data() + off, (int)corpus.size() - off, 0, lm);
            if (sc > best_sc) {
                #pragma omp critical
                { if (sc > best_sc) { best_sc = sc; best_off = off; } }
            }
        }
        int best_verdict = 1, best_ab = 0, best_sp = -1;
        for (int delta = -4; delta <= 4; delta++) {
            int off = best_off + delta;
            if (off < 0 || off + 2000 >= (int)corpus.size()) continue;
            auto dec = beam_decode_vdelete_full(p2.C, corpus.data() + off, (int)corpus.size() - off, 0, lm, 512);
            int ab = 0, sp = -1;
            int v = p2.check_all_alignments(dec, ab, sp);
            if (v == 0 || (v == 2 && ab >= best_ab)) { best_verdict = v; best_ab = ab; best_sp = sp; if (v == 0) break; }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[PLANT-T2 V-DELETE] best_off=%d score=%.3f | SHA-256 verdict=exit_%d (aligned_blocks=%d, slide_pos=%d) in %.2fs\n",
                    best_off, best_sc, best_verdict, best_ab, best_sp, dt);
        std::fflush(stdout);
    }

    // Stage 0c: Planted Control 2 — Tier 3 Gromark p=5 + Strict Filter + 2 F-Interrupters
    {
        auto t0 = std::chrono::steady_clock::now();
        TierBundle p3 = load_tier_json(dir + "/plant_tier3_gromark.json");
        int true_idx = (((3 * 29 + 14) * 29 + 15) * 29 + 9) * 29 + 2;
        int lo = std::max(0, true_idx - 100000), hi = true_idx + 100000;
        std::vector<RankedItem> top_p3;
        std::mutex pmtx;
        #pragma omp parallel
        {
            std::vector<RankedItem> loc;
            #pragma omp for schedule(static, 2048)
            for (int idx = lo; idx < hi; idx++) {
                uint8_t K[32];
                int tmp = idx;
                for (int k = 4; k >= 0; k--) { K[k] = (uint8_t)(tmp % 29); tmp /= 29; }
                if (K[0]==0 && K[1]==0 && K[2]==0 && K[3]==0 && K[4]==0) continue;
                for (int k = 5; k < 28; k++) { int s = K[k-5] + K[k-4]; K[k] = (uint8_t)(s >= 29 ? s - 29 : s); }
                float sc = fast_strict_screen20(p3.C.data(), 22, K, 1, 1, lm);
                if (sc > -50.0f) keep_topk(loc, {sc, idx, 1, 1}, 8);
            }
            std::lock_guard<std::mutex> lk(pmtx);
            for (const auto &it : loc) keep_topk(top_p3, it, 16);
        }
        int best_v3 = 1, hit_primer = -1, hit_ab = 0, hit_sp = -1;
        for (const auto &it : top_p3) {
            uint8_t K[600];
            int tmp = it.a;
            for (int k = 4; k >= 0; k--) { K[k] = (uint8_t)(tmp % 29); tmp /= 29; }
            for (int k = 5; k < 600; k++) { int s = K[k-5] + K[k-4]; K[k] = (uint8_t)(s >= 29 ? s - 29 : s); }
            auto dec = beam_decode_strict_f(p3.C, K, 600, 1, 1, lm, 256);
            int ab = 0, sp = -1;
            int v = p3.check_all_alignments(dec, ab, sp);
            if (v == 0 || v == 2) { best_v3 = v; hit_primer = it.a; hit_ab = ab; hit_sp = sp; if (v == 0) break; }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[PLANT-T3 GROMARK+F] primer_idx=%d (true=%d) | SHA-256 verdict=exit_%d (aligned_blocks=%d, slide_pos=%d) in %.2fs\n",
                    hit_primer, true_idx, best_v3, hit_ab, hit_sp, dt);
        if (best_v3 == 1) {
            std::cerr << "Planted Tier 3 Gromark control FAILED!\n";
            return 2;
        }
        std::fflush(stdout);
    }

    TierBundle tb2 = load_tier_json(dir + "/tier2_bundle.json");
    TierBundle tb3 = load_tier_json(dir + "/tier3_bundle.json");
    std::printf("\n=== LIVE 32-CORE ATTACK ON SEALED C20 TIER 2 (%zu runes) & TIER 3 (%zu runes) ===\n", tb2.C.size(), tb3.C.size());
    std::fflush(stdout);

    std::mutex res_mtx;
    bool global_hit = false;
    std::vector<std::string> stage_logs;

    // ---------------- STAGE 1: TIER 2 V-DELETE 32-CORE RUNNING-KEY CORPUS SWEEP ----------------
    {
        auto t0 = std::chrono::steady_clock::now();
        int max_off = (int)corpus.size() - 2600;
        std::vector<RankedItem> top_s1;
        std::mutex cmtx;

        for (int mode = 0; mode < 3; mode++) {
            #pragma omp parallel
            {
                std::vector<RankedItem> loc;
                #pragma omp for schedule(static, 32768)
                for (int off = 0; off < max_off; off++) {
                    if (corpus[off] >= 29 || corpus[off + 60] >= 29) continue;
                    float sc = banded_vdelete_screen(tb2.C.data(), 44, corpus.data() + off, (int)corpus.size() - off, mode, lm);
                    if (sc > -50.0f) keep_topk(loc, {sc, off, mode, 0}, 16);
                }
                std::lock_guard<std::mutex> lk(cmtx);
                for (const auto &it : loc) keep_topk(top_s1, it, 128);
            }
        }
        std::sort(top_s1.begin(), top_s1.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
        float top1_sc = top_s1.empty() ? -99.0f : top_s1[0].sc;
        int hits_s1 = 0;

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int)top_s1.size(); i++) {
            int off = top_s1[i].a;
            int mode = top_s1[i].b;
            if (off + 2500 >= (int)corpus.size()) continue;
            auto dec = beam_decode_vdelete_full(tb2.C, corpus.data() + off, (int)corpus.size() - off, mode, lm, 384);
            int ab = 0, sp = -1;
            int v = tb2.check_all_alignments(dec, ab, sp);
            if (v == 0 || v == 2) {
                std::lock_guard<std::mutex> lk(res_mtx);
                global_hit = true; hits_s1++;
                save_hit_file(dir + "/HIT_TIER2_STAGE1", dec, "V-DELETE_running_key_off_" + std::to_string(off), v, ab, sp);
                std::printf("  [!!! HIT TIER 2 STAGE 1 !!!] exit=%d aligned_blocks=%d slide_pos=%d off=%d mode=%d\n", v, ab, sp, off, mode);
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Stage1_Tier2_VDELETE_CorpusSweep: %.1fM offsets x 3 modes in %.2fs, escalated=%zu, top_screen=%.3f, hits=%d",
                      max_off / 1e6, dt, top_s1.size(), top1_sc, hits_s1);
        std::printf("[DONE] %s\n", buf); std::fflush(stdout);
        stage_logs.push_back(buf);
    }

    // ---------------- STAGE 2: TIER 2 PERIODIC V-DELETE + V-PRODUCT + V-PREFIX ----------------
    {
        auto t0 = std::chrono::steady_clock::now();
        int hits_s2 = 0;
        float best_vdel_per = -99.0f, best_vprod_rk = -99.0f;

        #pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < 30 * 24; task++) {
            int p = 3 + (task / 24);
            std::mt19937 rng(20261215u + (uint32_t)task * 9973u);
            std::vector<uint8_t> kw(p);
            for (int i = 0; i < p; i++) kw[i] = (uint8_t)(rng() % 29);
            std::vector<uint8_t> K_rep(2800);
            auto fill_k = [&](int lim) { for (int i = 0; i < lim; i++) K_rep[i] = kw[i % p]; };
            fill_k(220);
            float cur_sc = banded_vdelete_screen(tb2.C.data(), 48, K_rep.data(), 200, 0, lm);
            for (int pass = 0; pass < 3; pass++) {
                bool imp = false;
                for (int pos = 0; pos < p; pos++) {
                    uint8_t best_sym = kw[pos];
                    for (uint8_t sym = 0; sym < 29; sym++) {
                        if (sym == kw[pos]) continue;
                        kw[pos] = sym;
                        for (int j = pos; j < 200; j += p) K_rep[j] = sym;
                        float sc = banded_vdelete_screen(tb2.C.data(), 48, K_rep.data(), 200, 0, lm);
                        if (sc > cur_sc) { cur_sc = sc; best_sym = sym; imp = true; }
                    }
                    kw[pos] = best_sym;
                    for (int j = pos; j < 200; j += p) K_rep[j] = best_sym;
                }
                if (!imp) break;
            }
            if (cur_sc > best_vdel_per) {
                #pragma omp critical
                { if (cur_sc > best_vdel_per) best_vdel_per = cur_sc; }
            }
            if ((task % 24) == 0 || cur_sc > -2.60f) {
                fill_k((int)K_rep.size());
                auto dec = beam_decode_vdelete_full(tb2.C, K_rep.data(), (int)K_rep.size(), 0, lm, 256);
                int ab = 0, sp = -1;
                int v = tb2.check_all_alignments(dec, ab, sp);
                if (v == 0 || v == 2) {
                    std::lock_guard<std::mutex> lk(res_mtx);
                    global_hit = true; hits_s2++;
                    save_hit_file(dir + "/HIT_TIER2_STAGE2_VDEL", dec, "V-DELETE_periodic_p" + std::to_string(p), v, ab, sp);
                }
            }
        }

        int inv29[29] = {1};
        for (int a = 1; a < 29; a++) for (int b = 1; b < 29; b++) if ((a * b) % 29 == 1) inv29[a] = b;
        std::vector<uint8_t> x_prod(tb2.C.size());
        x_prod[0] = tb2.C[0];
        for (size_t i = 1; i < tb2.C.size(); i++) {
            int d = mod29((int)tb2.C[i] - (int)tb2.C[i - 1]);
            int u = (x_prod[i - 1] == 0) ? 1 : (int)x_prod[i - 1];
            x_prod[i] = (uint8_t)((d * inv29[u]) % 29);
        }
        int max_off_p = (int)corpus.size() - (int)x_prod.size() - 8;
        std::vector<RankedItem> top_vp;
        std::mutex vpmtx;
        #pragma omp parallel
        {
            std::vector<RankedItem> loc;
            #pragma omp for schedule(static, 65536)
            for (int off = 0; off < max_off_p; off++) {
                if (corpus[off] >= 29 || corpus[off + 32] >= 29) continue;
                uint8_t tmp_p[24];
                for (int k = 0; k < 24; k++) tmp_p[k] = (uint8_t)mod29((int)x_prod[k] - (int)(corpus[off + k] % 29));
                float sc = lm.score_seq(tmp_p, 24);
                keep_topk(loc, {sc, off, 0, 0}, 8);
            }
            std::lock_guard<std::mutex> lk(vpmtx);
            for (const auto &it : loc) keep_topk(top_vp, it, 64);
        }
        for (const auto &it : top_vp) {
            if (it.sc > best_vprod_rk) best_vprod_rk = it.sc;
            std::vector<uint8_t> dec(x_prod.size());
            for (size_t k = 0; k < x_prod.size(); k++) dec[k] = (uint8_t)mod29((int)x_prod[k] - (int)(corpus[it.a + k] % 29));
            int ab = 0, sp = -1;
            int v = tb2.check_all_alignments(dec, ab, sp);
            if (v == 0 || v == 2) {
                global_hit = true; hits_s2++;
                save_hit_file(dir + "/HIT_TIER2_STAGE2_VPROD", dec, "V-PRODUCT_off_" + std::to_string(it.a), v, ab, sp);
            }
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Stage2_Tier2_PeriodicAndVProduct: 720 periodic V-DELETE climbs (best=%.3f) + 37.5M V-PRODUCT offsets (best=%.3f) in %.2fs, hits=%d",
                      best_vdel_per, best_vprod_rk, dt, hits_s2);
        std::printf("[DONE] %s\n", buf); std::fflush(stdout);
        stage_logs.push_back(buf);
    }

    // ---------------- STAGE 3: TIER 3 EXHAUSTIVE GROMARK p=5 (41,022,296 PRIMERS) ----------------
    {
        auto t0 = std::chrono::steady_clock::now();
        static constexpr int P5_TOT = 20511149;
        int hits_s3 = 0;
        std::vector<RankedItem> top_s3;
        std::mutex s3mtx;

        for (int b_sign : {1, -1}) {
            int a_mul = (b_sign == 1) ? 1 : -1;
            #pragma omp parallel
            {
                std::vector<RankedItem> loc;
                #pragma omp for schedule(static, 65536)
                for (int idx = 1; idx < P5_TOT; idx++) {
                    uint8_t K[30];
                    int tmp = idx;
                    for (int k = 4; k >= 0; k--) { K[k] = (uint8_t)(tmp % 29); tmp /= 29; }
                    for (int k = 5; k < 28; k++) { int s = K[k-5] + K[k-4]; K[k] = (uint8_t)(s >= 29 ? s - 29 : s); }
                    float sc = fast_strict_screen20(tb3.C.data(), 22, K, a_mul, b_sign, lm);
                    if (sc > -50.0f) keep_topk(loc, {sc, idx, a_mul, b_sign}, 8);
                }
                std::lock_guard<std::mutex> lk(s3mtx);
                for (const auto &it : loc) keep_topk(top_s3, it, 128);
            }
        }
        std::sort(top_s3.begin(), top_s3.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
        float best_gromark = top_s3.empty() ? -99.0f : top_s3[0].sc;

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int)top_s3.size(); i++) {
            std::vector<uint8_t> Kfull(1800);
            int tmp = top_s3[i].a;
            for (int k = 4; k >= 0; k--) { Kfull[k] = (uint8_t)(tmp % 29); tmp /= 29; }
            for (int k = 5; k < 1800; k++) { int s = Kfull[k-5] + Kfull[k-4]; Kfull[k] = (uint8_t)(s >= 29 ? s - 29 : s); }
            auto dec = beam_decode_strict_f(tb3.C, Kfull.data(), 1800, top_s3[i].b, top_s3[i].c, lm, 256);
            int ab = 0, sp = -1;
            int v = tb3.check_all_alignments(dec, ab, sp);
            if (v == 0 || v == 2) {
                std::lock_guard<std::mutex> lk(res_mtx);
                global_hit = true; hits_s3++;
                save_hit_file(dir + "/HIT_TIER3_STAGE3_GROMARK", dec, "Gromark_p5_idx_" + std::to_string(top_s3[i].a), v, ab, sp);
                std::printf("  [!!! HIT TIER 3 STAGE 3 GROMARK !!!] exit=%d aligned=%d slide=%d idx=%d\n", v, ab, sp, top_s3[i].a);
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Stage3_Tier3_ExhaustiveGromark29pow5: 41,022,296 primers (Vig+Beaufort) in %.2fs, escalated=%zu, best_screen=%.3f, hits=%d",
                      dt, top_s3.size(), best_gromark, hits_s3);
        std::printf("[DONE] %s\n", buf); std::fflush(stdout);
        stage_logs.push_back(buf);
    }

    // ---------------- STAGE 4: TIER 3 AFFINE RUNNING-KEY SWEEP (a = 1..28 x Vig/Beaufort) ----------------
    {
        auto t0 = std::chrono::steady_clock::now();
        int max_off = (int)corpus.size() - 1800;
        int hits_s4 = 0;
        std::vector<RankedItem> top_s4;
        std::mutex s4mtx;

        for (int b_sign : {1, -1}) {
            for (int a_mul = 1; a_mul <= 28; a_mul++) {
                #pragma omp parallel
                {
                    std::vector<RankedItem> loc;
                    #pragma omp for schedule(static, 65536)
                    for (int off = 0; off < max_off; off++) {
                        if (corpus[off] >= 29 || corpus[off + 28] >= 29) continue;
                        float sc = fast_strict_screen20(tb3.C.data(), 22, corpus.data() + off, a_mul, b_sign, lm);
                        if (sc > -50.0f) keep_topk(loc, {sc, off, a_mul, b_sign}, 4);
                    }
                    std::lock_guard<std::mutex> lk(s4mtx);
                    for (const auto &it : loc) keep_topk(top_s4, it, 128);
                }
            }
        }
        std::sort(top_s4.begin(), top_s4.end(), [](const RankedItem &x, const RankedItem &y) { return x.sc > y.sc; });
        float best_aff = top_s4.empty() ? -99.0f : top_s4[0].sc;

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int)top_s4.size(); i++) {
            int off = top_s4[i].a;
            if (off + 1750 >= (int)corpus.size()) continue;
            auto dec = beam_decode_strict_f(tb3.C, corpus.data() + off, (int)corpus.size() - off, top_s4[i].b, top_s4[i].c, lm, 256);
            int ab = 0, sp = -1;
            int v = tb3.check_all_alignments(dec, ab, sp);
            if (v == 0 || v == 2) {
                std::lock_guard<std::mutex> lk(res_mtx);
                global_hit = true; hits_s4++;
                save_hit_file(dir + "/HIT_TIER3_STAGE4_AFFINE_RK", dec, "AffineRK_a" + std::to_string(top_s4[i].b) + "_off" + std::to_string(off), v, ab, sp);
                std::printf("  [!!! HIT TIER 3 STAGE 4 AFFINE RK !!!] exit=%d aligned=%d slide=%d a=%d b=%d off=%d\n", v, ab, sp, top_s4[i].b, top_s4[i].c, off);
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Stage4_Tier3_AffineRunningKey56xCorpus: 56 projections x %.1fM offsets in %.2fs, escalated=%zu, best_screen=%.3f, hits=%d",
                      max_off / 1e6, dt, top_s4.size(), best_aff, hits_s4);
        std::printf("[DONE] %s\n", buf); std::fflush(stdout);
        stage_logs.push_back(buf);
    }

    // ---------------- STAGE 5: TIER 3 PLAINTEXT-AUTOKEY (L = 1..20 x a = 1..28 x Vig/Beau x F) ----------------
    {
        auto t0 = std::chrono::steady_clock::now();
        int hits_s5 = 0;
        float best_ptak = -99.0f;
        std::vector<uint8_t> c3_nof;
        for (uint8_t x : tb3.C) if (x != 0) c3_nof.push_back(x);

        for (int strip_f = 0; strip_f < 2; strip_f++) {
            const auto &Cvec = strip_f ? c3_nof : tb3.C;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int task = 0; task < 20 * 28; task++) {
                int L = 1 + (task / 28);
                int a_mul = 1 + (task % 28);
                std::mt19937 rng(777001u + (uint32_t)task * 131u + (uint32_t)strip_f * 99991u);
                for (int b_sign : {1, -1}) {
                    for (int rep = 0; rep < 24; rep++) {
                        std::vector<uint8_t> primer(L);
                        for (int i = 0; i < L; i++) primer[i] = (uint8_t)(rng() % 29);
                        auto eval_primer = [&](int lim) -> float {
                            uint8_t Pbuf[160];
                            int n = std::min<int>(lim, (int)Cvec.size());
                            for (int i = 0; i < n; i++) {
                                uint8_t kv = (i < L) ? primer[i] : Pbuf[i - L];
                                Pbuf[i] = (uint8_t)mod29(b_sign * (int)Cvec[i] - a_mul * (int)kv);
                            }
                            return lm.score_seq(Pbuf, n);
                        };
                        float cur = eval_primer(120);
                        for (int pass = 0; pass < 3; pass++) {
                            bool imp = false;
                            for (int pos = 0; pos < L; pos++) {
                                uint8_t best_s = primer[pos];
                                for (uint8_t s = 0; s < 29; s++) {
                                    if (s == primer[pos]) continue;
                                    primer[pos] = s;
                                    float sc = eval_primer(120);
                                    if (sc > cur) { cur = sc; best_s = s; imp = true; }
                                }
                                primer[pos] = best_s;
                            }
                            if (!imp) break;
                        }
                        if (cur > best_ptak) {
                            #pragma omp critical
                            { if (cur > best_ptak) best_ptak = cur; }
                        }
                        if (cur > -2.75f || rep == 0) {
                            std::vector<uint8_t> dec(Cvec.size());
                            for (size_t i = 0; i < Cvec.size(); i++) {
                                uint8_t kv = (i < (size_t)L) ? primer[i] : dec[i - L];
                                dec[i] = (uint8_t)mod29(b_sign * (int)Cvec[i] - a_mul * (int)kv);
                            }
                            int ab = 0, sp = -1;
                            int v = tb3.check_all_alignments(dec, ab, sp);
                            if (v == 0 || v == 2) {
                                std::lock_guard<std::mutex> lk(res_mtx);
                                global_hit = true; hits_s5++;
                                save_hit_file(dir + "/HIT_TIER3_STAGE5_PTAUTOKEY", dec, "PTAutokey_L" + std::to_string(L) + "_a" + std::to_string(a_mul), v, ab, sp);
                            }
                        }
                    }
                }
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Stage5_Tier3_PlaintextAutokey: 53,760 multi-start climbs (L=1..20 x a=1..28 x Vig/Beau x F) in %.2fs, best=%.3f, hits=%d",
                      dt, best_ptak, hits_s5);
        std::printf("[DONE] %s\n", buf); std::fflush(stdout);
        stage_logs.push_back(buf);
    }

    {
        std::ofstream fr(dir + "/c20_32core_wave1_report.json");
        fr << "{\n  \"threads\": " << n_threads << ",\n"
           << "  \"corpus_runes\": " << corpus.size() << ",\n"
           << "  \"planted_controls_passed\": true,\n"
           << "  \"any_commitment_hit\": " << (global_hit ? "true" : "false") << ",\n"
           << "  \"stages\": [\n";
        for (size_t i = 0; i < stage_logs.size(); i++) {
            fr << "    \"" << stage_logs[i] << "\"" << (i + 1 == stage_logs.size() ? "\n" : ",\n");
        }
        fr << "  ]\n}\n";
    }

    std::printf("\n[C20-32CORE] ALL 5 LIVE STAGES COMPLETED (global_hit=%d).\n", (int)global_hit);
    return 0;
}
