// Blade-2A/2B Solver: Native Exact F-Interrupter Epsilon WFST + Dual-Model (English-P / Latin-K) Decoder
#include "blade2_fint_wfst.hpp"
#include <chrono>
#include <iomanip>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <plain_model.bin> <cipher.txt> <out_plain_runes.txt>"
                  << " [--key-model <key_model.bin>] [--supp 0.8074246] [--f-rate 0.020]"
                  << " [--allow-word-end-f 0] [--atbash 0] [--beam 5632]"
                  << " [--out-deint-cipher <clean_cipher.txt>] [--out-meta <meta.json>]\n";
        return 1;
    }
    std::string p_model_path = argv[1], cipher_path = argv[2], out_plain = argv[3];
    std::string k_model_path = p_model_path, out_deint_cip, out_meta;
    float supp = 0.8074246f, f_rate = 0.020f;
    bool allow_word_end_f = false, atbash = false;
    int beam_w = 5632;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--key-model" && i + 1 < argc) k_model_path = argv[++i];
        else if (a == "--supp" && i + 1 < argc) supp = std::stof(argv[++i]);
        else if (a == "--f-rate" && i + 1 < argc) f_rate = std::stof(argv[++i]);
        else if (a == "--allow-word-end-f" && i + 1 < argc) allow_word_end_f = (std::stoi(argv[++i]) != 0);
        else if (a == "--atbash" && i + 1 < argc) atbash = (std::stoi(argv[++i]) != 0);
        else if (a == "--beam" && i + 1 < argc) beam_w = std::stoi(argv[++i]);
        else if (a == "--out-deint-cipher" && i + 1 < argc) out_deint_cip = argv[++i];
        else if (a == "--out-meta" && i + 1 < argc) out_meta = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    ModelBundle mb_P, mb_K_storage;
    mb_P.load(p_model_path);
    const bool same_model = (k_model_path == p_model_path);
    if (!same_model) mb_K_storage.load(k_model_path);
    ModelBundle& mb_K = same_model ? mb_P : mb_K_storage;

    FastBigramHash bg_P, bg_K_storage;
    FastTrigramHash tg_P, tg_K_storage;
    bg_P.build(mb_P); tg_P.build(mb_P);
    if (!same_model) { bg_K_storage.build(mb_K); tg_K_storage.build(mb_K); }
    const FastBigramHash& bg_K = same_model ? bg_P : bg_K_storage;
    const FastTrigramHash& tg_K = same_model ? tg_P : tg_K_storage;

    ParsedCipher pc = parse_cipher_file(cipher_path, atbash);
    const int T = (int)pc.C.size(), M = (int)pc.slots.size();

    // Mark candidate null-F positions (pc.C[t] == 0, non-doublet)
    std::vector<uint8_t> is_f_cand(T, 0);
    int n_fcands = 0;
    if (f_rate > 1e-6f) {
        for (int m = 0; m < M; ++m) {
            const auto& sl = pc.slots[m];
            if (sl.len <= 1 && !allow_word_end_f) continue;
            for (int j = 0; j < sl.len; ++j) {
                int t = sl.start + j;
                if (pc.C[t] != 0) continue;
                if (t == 0 && !allow_word_end_f) continue;
                if (t > 0 && pc.C[t - 1] == 0) continue;
                if (t + 1 < T && pc.C[t + 1] == 0) continue;
                if (!allow_word_end_f && j == sl.len - 1) continue;
                is_f_cand[t] = 1;
                n_fcands++;
            }
        }
    }

    // Stage 1: Bidirectional 7-Gram FB Skip-Pair + F-Epsilon Trellis
    std::vector<std::array<float, 30>> F_post30, B_post30;
    {
        int p1_w = 2048;
        std::thread th([&]() {
            run_fint_pair_beam_fb_dir(mb_P, mb_K, pc, is_f_cand, supp, f_rate, false, p1_w, F_post30);
        });
        run_fint_pair_beam_fb_dir(mb_P, mb_K, pc, is_f_cand, supp, f_rate, true, p1_w, B_post30);
        th.join();
    }
    std::vector<std::array<float, 30>> L_bidir30(T);
    for (int t = 0; t < T; ++t) {
        float mx = NEG_INF;
        for (int p = 0; p < 30; ++p) {
            L_bidir30[t][p] = 0.50f * (F_post30[t][p] + B_post30[t][p]);
            mx = std::max(mx, L_bidir30[t][p]);
        }
        for (int p = 0; p < 30; ++p) L_bidir30[t][p] -= mx;
    }
    std::vector<std::array<float, 30>>().swap(F_post30);
    std::vector<std::array<float, 30>>().swap(B_post30);

    uint32_t nw_P = (uint32_t)mb_P.words.size();
    uint32_t nw_K = (uint32_t)mb_K.words.size();
    std::vector<float> base_uni_K(nw_K);
    for (uint32_t i = 0; i < nw_K; ++i) {
        float lu = mb_K.words[i].log_uni;
        if (mb_K.words[i].len == 1) {
            uint8_t r0 = mb_K.words[i].runes[0];
            if (r0 != 24 && r0 != 10 && r0 != 3 && r0 != 18) lu -= 4.5f;
        }
        base_uni_K[i] = lu;
    }

    // Stage 2: Round-1 Variable-Length F-Epsilon Joint WFST
    PWfstTries pt1; pt1.build(mb_P);
    KWfstTries kt1; kt1.build(mb_K, &base_uni_K);
    std::vector<std::array<float, 30>> post_r1;
    std::vector<uint8_t> P_r1 = run_fint_wfst_fwd(
        mb_P, pt1, bg_P, tg_P, mb_K, kt1, bg_K, tg_K,
        pc, is_f_cand, supp, f_rate, L_bidir30, std::min(beam_w, 4096), 0.06f, &post_r1
    );

    // Stage 3: Document Self-Cache on De-Interrupted Round-1 Words & Key Stream
    std::unordered_map<std::vector<uint8_t>, uint32_t, VecHashU8> wmap_P;
    wmap_P.reserve(nw_P + 256);
    for (uint32_t i = 0; i < nw_P; ++i)
        wmap_P.emplace(std::vector<uint8_t>(mb_P.words[i].runes, mb_P.words[i].runes + mb_P.words[i].len), i);

    std::vector<float> doc_P(nw_P, 0.0f), doc_K(nw_K, 0.0f);
    float tot_P = 0.0f, tot_K = 0.0f;
    std::vector<uint8_t> C_clean1;
    std::vector<std::array<float, N_RUNES>> E_clean1;
    C_clean1.reserve(T); E_clean1.reserve(T);

    for (int m = 0; m < M; ++m) {
        const auto& sl = pc.slots[m];
        std::vector<uint8_t> wr;
        for (int j = 0; j < sl.len; ++j) {
            int t = sl.start + j;
            if (P_r1[t] == F_NULL_SYM) continue;
            wr.push_back(P_r1[t]);
            C_clean1.push_back(pc.C[t]);
            std::array<float, N_RUNES> ep;
            float mx = NEG_INF;
            for (int p = 0; p < N_RUNES; ++p) {
                ep[p] = 0.55f * post_r1[t][p] + 0.45f * L_bidir30[t][p];
                mx = std::max(mx, ep[p]);
            }
            for (int p = 0; p < N_RUNES; ++p) ep[p] -= mx;
            E_clean1.push_back(ep);
        }
        auto it = wmap_P.find(wr);
        if (it != wmap_P.end() && wr.size() >= 4) { doc_P[it->second] += 1.0f; tot_P += 1.0f; }
    }

    KLexTrie kseg; kseg.build(mb_K, nw_K, &base_uni_K);
    {
        std::vector<std::array<float, N_RUNES>> dummy;
        std::vector<KWordEdge> kp;
        if (!C_clean1.empty()) {
            run_k_word_lattice_fb(mb_K, kseg, bg_K, C_clean1, supp, E_clean1, dummy, &kp);
            for (const auto& ke : kp) {
                if (ke.word_id != UINT32_MAX && ke.word_id < nw_K && mb_K.words[ke.word_id].len >= 4) {
                    doc_K[ke.word_id] += 1.0f; tot_K += 1.0f;
                }
            }
        }
    }

    std::vector<float> uni_P(nw_P), uni_K(nw_K);
    for (uint32_t i = 0; i < nw_P; ++i) {
        double ps = std::exp((double)mb_P.words[i].log_uni);
        double pp = (mb_P.words[i].len >= 4 && tot_P > 10.0f) ? (0.84 * ps + 0.16 * (doc_P[i] / tot_P)) : ps;
        uni_P[i] = (float)std::log(std::max(pp, 1e-12));
    }
    for (uint32_t i = 0; i < nw_K; ++i) {
        double ps = std::exp((double)base_uni_K[i]);
        double pk = (mb_K.words[i].len >= 4 && tot_K > 10.0f) ? (0.86 * ps + 0.14 * (doc_K[i] / tot_K)) : ps;
        uni_K[i] = (float)std::log(std::max(pk, 1e-12));
    }

    // Stage 4: Round-2 Cache-Adapted Consensus F-Epsilon WFST
    std::vector<std::array<float, 30>> L_cons30(T);
    for (int t = 0; t < T; ++t) {
        float mx = NEG_INF;
        for (int p = 0; p < 30; ++p) {
            L_cons30[t][p] = 0.62f * post_r1[t][p] + 0.38f * L_bidir30[t][p];
            mx = std::max(mx, L_cons30[t][p]);
        }
        for (int p = 0; p < 30; ++p) L_cons30[t][p] -= mx;
    }
    PWfstTries pt2; pt2.build(mb_P, &uni_P);
    KWfstTries kt2; kt2.build(mb_K, &uni_K);
    std::vector<uint8_t> P_fin = run_fint_wfst_fwd(
        mb_P, pt2, bg_P, tg_P, mb_K, kt2, bg_K, tg_K,
        pc, is_f_cand, supp, f_rate, L_cons30, beam_w, 0.22f, nullptr
    );

    // Emit de-interrupted Plaintext & De-Interrupted Cipher
    std::ofstream out_p(out_plain, std::ios::binary);
    std::ofstream out_c;
    if (!out_deint_cip.empty()) out_c.open(out_deint_cip, std::ios::binary);

    std::vector<int> skipped_f_pos;
    std::vector<int> clean_P_flat;
    int emitted_words = 0;
    for (int m = 0; m < M; ++m) {
        const auto& sl = pc.slots[m];
        std::vector<uint8_t> wp, wc;
        for (int j = 0; j < sl.len; ++j) {
            int t = sl.start + j;
            if (P_fin[t] == F_NULL_SYM) {
                skipped_f_pos.push_back(t);
            } else {
                wp.push_back(P_fin[t]);
                wc.push_back(pc.C[t]);
                clean_P_flat.push_back((int)P_fin[t]);
            }
        }
        if (!wp.empty()) {
            for (uint8_t r : wp) out_p << gp_rune_utf8(r);
            out_p << (sl.is_period ? "." : "-");
            if (out_c.is_open()) {
                for (uint8_t r : wc) out_c << gp_rune_utf8(r);
                out_c << (sl.is_period ? "." : "-");
            }
            emitted_words++;
            if (emitted_words % 12 == 0) {
                out_p << "\n";
                if (out_c.is_open()) out_c << "\n";
            }
        }
    }
    out_p << "\n";
    if (out_c.is_open()) out_c << "\n";

    if (!out_meta.empty()) {
        std::ofstream om(out_meta, std::ios::binary);
        om << "{\n  \"printed_runes\": " << T << ",\n  \"f_candidates\": " << n_fcands
           << ",\n  \"f_skipped_count\": " << skipped_f_pos.size()
           << ",\n  \"deinterrupted_runes\": " << clean_P_flat.size()
           << ",\n  \"elapsed_sec\": " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
           << ",\n  \"skipped_f_indices\": [";
        for (size_t i = 0; i < skipped_f_pos.size(); ++i) { if (i) om << ","; om << skipped_f_pos[i]; }
        om << "],\n  \"clean_P\": [";
        for (size_t i = 0; i < clean_P_flat.size(); ++i) { if (i) om << ","; om << clean_P_flat[i]; }
        om << "]\n}\n";
    }
    return 0;
}
