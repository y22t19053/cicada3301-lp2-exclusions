// Blade-2C: Hidden-Hole V-DELETE (p=0.187) 116-ary (Gap, Rune) Subsequence Word-WFST + Key-Hole Trellis Decoder
#include "blade1_wfst_helpers.hpp"
#include <chrono>
#include <iomanip>

static constexpr int MAX_GAP = 3;
static constexpr int N_GSYM = (MAX_GAP + 1) * N_RUNES; // 4 * 29 = 116

struct TopCharArcs {
    struct Arc { uint8_t sym; float lp; uint32_t nxt; };
    std::vector<std::array<Arc, 4>> top4;

    void build(const CharTrieLM& lm) {
        size_t nn = lm.nodes.size();
        top4.resize(nn);
        float lpb[30]; uint32_t nsb[30];
        for (size_t u = 0; u < nn; ++u) {
            lm.expand((uint32_t)u, lpb, nsb);
            int ord[N_RUNES];
            for (int r = 0; r < N_RUNES; ++r) ord[r] = r;
            std::partial_sort(ord, ord + 4, ord + N_RUNES, [&](int a, int b) { return lpb[a] > lpb[b]; });
            for (int k = 0; k < 4; ++k) {
                int r = ord[k];
                top4[u][k] = Arc{(uint8_t)r, lpb[r], nsb[r]};
            }
        }
    }
};

static void run_vdel_char_fb_dir(
    const ModelBundle& mb, const TopCharArcs& top_p, const TopCharArcs& top_k,
    const ParsedCipher& pc, bool reverse_dir, int beam_w,
    std::vector<std::array<float, N_RUNES>>& out_p_post)
{
    const int T = (int)pc.C.size();
    const CharTrieLM& lmp = reverse_dir ? mb.char_p_rev : mb.char_p_fwd;
    const CharTrieLM& lmk = reverse_dir ? mb.char_k_rev : mb.char_k_fwd;
    const float LP_KEEP = std::log(0.813f), LP_DEL = std::log(0.187f), LP_CLASH = -3.3673f;

    std::vector<uint64_t> states((size_t)(T + 1) * beam_w, 0ULL);
    std::vector<float> alphas((size_t)(T + 1) * beam_w, NEG_INF);
    std::vector<int> counts(T + 1, 0);
    states[0] = ((uint64_t)lmp.root_ctx_child[SP_SYM] << 32) | 0ULL;
    alphas[0] = 0.0f; counts[0] = 1;

    uint32_t hcap = 1;
    while ((int)hcap < beam_w * 512) hcap <<= 1;
    const uint32_t hmask = hcap - 1;
    std::vector<uint64_t> h_key(hcap, UINT64_MAX), cand_keys;
    std::vector<uint32_t> h_idx(hcap, 0), touched;
    std::vector<float> cand_scores;
    touched.reserve(beam_w * 16); cand_keys.reserve(beam_w * 16); cand_scores.reserve(beam_w * 16);

    float step_best = NEG_INF;
    auto add_hyp = [&](uint32_t sp, uint32_t sk, float sc) {
        if (sc < step_best - 13.0f) return;
        if (touched.size() * 2 >= hcap && sc < step_best - 5.5f) return;
        if (sc > step_best) step_best = sc;
        uint64_t key = ((uint64_t)sp << 32) | sk;
        uint32_t h = (uint32_t)((key * 11400714819323198485ULL) >> 32) & hmask;
        while (true) {
            if (h_key[h] == key) { cand_scores[h_idx[h]] = logaddexp(cand_scores[h_idx[h]], sc); return; }
            if (h_key[h] == UINT64_MAX) {
                if (touched.size() + 64 >= hcap) return;
                uint32_t idx = (uint32_t)cand_keys.size();
                h_key[h] = key; h_idx[h] = idx;
                touched.push_back(h); cand_keys.push_back(key); cand_scores.push_back(sc);
                return;
            }
            h = (h + 1) & hmask;
        }
    };

    float lpp[30], lpk[30];
    uint32_t nsp[30], nsk[30];
    std::vector<int> ord;

    for (int s = 0; s < T; ++s) {
        int t = reverse_dir ? (T - 1 - s) : s;
        uint8_t ct = pc.C[t];
        bool has_prev = (!reverse_dir) ? (t >= 1) : (t + 1 < T);
        uint8_t c_adj = (!reverse_dir) ? (t >= 1 ? pc.C[t - 1] : 255) : (t + 1 < T ? pc.C[t + 1] : 255);
        bool is_dbl = has_prev && (ct == c_adj);
        bool emit_sp = (!reverse_dir) ? (t > 0 && pc.word_start_flag[t]) : (s > 0 && pc.word_start_flag[t + 1]);

        step_best = NEG_INF; cand_keys.clear(); cand_scores.clear();
        for (uint32_t h : touched) h_key[h] = UINT64_MAX;
        touched.clear();

        int nw = counts[s];
        const uint64_t* st_s = &states[(size_t)s * beam_w];
        const float* al_s = &alphas[(size_t)s * beam_w];

        for (int bi = 0; bi < nw; ++bi) {
            uint32_t sp_in = (uint32_t)(st_s[bi] >> 32), sk_in = (uint32_t)(st_s[bi] & 0xFFFFFFFFULL);
            float a_in = al_s[bi];
            if (a_in < -12.0f) continue;

            uint32_t sp0 = sp_in;
            float a0 = a_in;
            if (emit_sp) { uint32_t sp_m; a0 += lmp.step(sp0, SP_SYM, sp_m); sp0 = sp_m; }

            // d = 0 deleted runes (STRICTLY FORBIDDEN on printed doublets C[t] == C[t-1]!)
            if (!is_dbl) {
                lmp.expand(sp0, lpp, nsp);
                lmk.expand(sk_in, lpk, nsk);
                float base_d0 = a0 + LP_KEEP;
                for (int p = 0; p < N_RUNES; ++p) {
                    int ka = (ct + N_RUNES - p) % N_RUNES;
                    float sc0 = base_d0 + lpp[p] + lpk[ka];
                    add_hyp(nsp[p], nsk[ka], sc0);
                    if (!reverse_dir && t >= 1 && sc0 + LP_CLASH >= step_best - 11.5f) {
                        int kb = (pc.C[t - 1] + N_RUNES - p) % N_RUNES;
                        uint32_t ska1;
                        add_hyp(nsp[p], ska1, base_d0 + lpp[p] + LP_CLASH + lpk[kb] + lmk.step(nsk[kb], ka, ska1));
                    }
                }
            }

            // d = 1 deleted rune: contextual 7-gram imputation via Top-3 P arcs x Top-3 K arcs (+0.95 mass norm)
            if (a0 + LP_DEL + LP_KEEP >= -14.5f) {
                float base_d1 = a0 + LP_DEL + LP_KEEP + 0.90f;
                const auto& tp = top_p.top4[sp0];
                const auto& tk = top_k.top4[sk_in];
                for (int ip = 0; ip < 3; ++ip) {
                    uint32_t sp1 = tp[ip].nxt;
                    float sp1_lp = base_d1 + tp[ip].lp;
                    if (sp1_lp < step_best - 10.5f) continue;
                    lmp.expand(sp1, lpp, nsp);
                    for (int ik = 0; ik < 3; ++ik) {
                        uint32_t sk1 = tk[ik].nxt;
                        float j1_lp = sp1_lp + tk[ik].lp;
                        if (j1_lp < step_best - 9.0f) continue;
                        lmk.expand(sk1, lpk, nsk);
                        for (int p = 0; p < N_RUNES; ++p) {
                            int ka = (ct + N_RUNES - p) % N_RUNES;
                            add_hyp(nsp[p], nsk[ka], j1_lp + lpp[p] + lpk[ka]);
                        }
                    }
                }
            }

            // d = 2 deleted runes: Top-2 x Top-2 contextual jump
            if (a0 + 2.0f * LP_DEL + LP_KEEP >= -15.0f) {
                uint32_t sp2 = top_p.top4[top_p.top4[sp0][0].nxt][0].nxt;
                uint32_t sk2 = top_k.top4[top_k.top4[sk_in][0].nxt][0].nxt;
                float base_d2 = a0 + 2.0f * LP_DEL + LP_KEEP + 1.85f
                              + top_p.top4[sp0][0].lp + top_p.top4[top_p.top4[sp0][0].nxt][0].lp
                              + top_k.top4[sk_in][0].lp + top_k.top4[top_k.top4[sk_in][0].nxt][0].lp;
                if (base_d2 >= step_best - 8.5f) {
                    lmp.expand(sp2, lpp, nsp);
                    lmk.expand(sk2, lpk, nsk);
                    for (int p = 0; p < N_RUNES; ++p) {
                        int ka = (ct + N_RUNES - p) % N_RUNES;
                        add_hyp(nsp[p], nsk[ka], base_d2 + lpp[p] + lpk[ka]);
                    }
                }
            }
        }

        int nc = (int)cand_keys.size(), keep = std::min(nc, beam_w);
        ord.resize(nc);
        for (int i = 0; i < nc; ++i) ord[i] = i;
        if (nc > beam_w)
            std::nth_element(ord.begin(), ord.begin() + beam_w, ord.end(), [&](int a, int b) { return cand_scores[a] > cand_scores[b]; });
        float mx = NEG_INF;
        for (int i = 0; i < keep; ++i) mx = std::max(mx, cand_scores[ord[i]]);
        for (int i = 0; i < keep; ++i) {
            states[(size_t)(s + 1) * beam_w + i] = cand_keys[ord[i]];
            alphas[(size_t)(s + 1) * beam_w + i] = cand_scores[ord[i]] - mx;
        }
        counts[s + 1] = keep;
    }

    // Approximate marginal extraction across forward beam states at each step s
    out_p_post.assign(T, std::array<float, N_RUNES>{});
    for (int t = 0; t < T; ++t) out_p_post[t].fill(-12.0f);

    for (int s = 0; s < T; ++s) {
        int t = reverse_dir ? (T - 1 - s) : s;
        uint8_t ct = pc.C[t];
        bool has_prev = (!reverse_dir) ? (t >= 1) : (t + 1 < T);
        uint8_t c_adj = (!reverse_dir) ? (t >= 1 ? pc.C[t - 1] : 255) : (t + 1 < T ? pc.C[t + 1] : 255);
        bool is_dbl = has_prev && (ct == c_adj);
        bool emit_sp = (!reverse_dir) ? (t > 0 && pc.word_start_flag[t]) : (s > 0 && pc.word_start_flag[t + 1]);

        std::array<float, N_RUNES> acc; acc.fill(NEG_INF);
        int nw = std::min(counts[s], 384);
        const uint64_t* st_s = &states[(size_t)s * beam_w];
        const float* al_s = &alphas[(size_t)s * beam_w];

        for (int bi = 0; bi < nw; ++bi) {
            uint32_t sp0 = (uint32_t)(st_s[bi] >> 32), sk0 = (uint32_t)(st_s[bi] & 0xFFFFFFFFULL);
            float a0 = al_s[bi];
            if (a0 < -8.5f) continue;
            if (emit_sp) { uint32_t sp_m; a0 += lmp.step(sp0, SP_SYM, sp_m); sp0 = sp_m; }
            if (!is_dbl) {
                lmp.expand(sp0, lpp, nsp); lmk.expand(sk0, lpk, nsk);
                for (int p = 0; p < N_RUNES; ++p)
                    acc[p] = logaddexp(acc[p], a0 + LP_KEEP + lpp[p] + lpk[(ct + N_RUNES - p) % N_RUNES]);
            }
            const auto& tp = top_p.top4[sp0];
            const auto& tk = top_k.top4[sk0];
            lmp.expand(tp[0].nxt, lpp, nsp); lmk.expand(tk[0].nxt, lpk, nsk);
            float b1 = a0 + LP_DEL + LP_KEEP + 0.90f + tp[0].lp + tk[0].lp;
            for (int p = 0; p < N_RUNES; ++p)
                acc[p] = logaddexp(acc[p], b1 + lpp[p] + lpk[(ct + N_RUNES - p) % N_RUNES]);
        }
        float mx = NEG_INF;
        for (int p = 0; p < N_RUNES; ++p) mx = std::max(mx, acc[p]);
        if (mx > -1e20f) {
            for (int p = 0; p < N_RUNES; ++p) out_p_post[t][p] = std::max(acc[p] - mx, -12.0f);
        }
    }
}

struct PSubseqTries {
    struct LeafTerm { uint32_t wid; uint8_t g_tail; float log_w; };
    struct Node {
        int32_t child[N_GSYM];
        std::vector<uint8_t> active_syms;
        uint32_t term_start = 0, term_count = 0;
        float Z = NEG_INF;
        Node() { std::fill(child, child + N_GSYM, -1); }
    };
    struct LenTrie {
        std::vector<Node> nodes;
        std::vector<LeafTerm> terms;
    };
    LenTrie by_plen[MAX_WORD_LEN + 1];

    static float compute_Z(LenTrie& lt, int u) {
        float z = NEG_INF;
        for (uint32_t ti = 0; ti < lt.nodes[u].term_count; ++ti)
            z = logaddexp(z, lt.terms[lt.nodes[u].term_start + ti].log_w);
        for (uint8_t sym : lt.nodes[u].active_syms) {
            int c = lt.nodes[u].child[sym];
            z = logaddexp(z, compute_Z(lt, c));
        }
        lt.nodes[u].Z = z;
        return z;
    }

    void build(const ModelBundle& mb, uint32_t max_vocab = 38000) {
        const float LP_KEEP = std::log(0.813f), LP_DEL = std::log(0.187f);
        const uint32_t NW = std::min((uint32_t)mb.words.size(), max_vocab);
        std::vector<std::vector<std::vector<LeafTerm>>> nterms(MAX_WORD_LEN + 1);
        for (int L = 1; L <= MAX_WORD_LEN; ++L) {
            by_plen[L].nodes.clear();
            by_plen[L].nodes.emplace_back();
            nterms[L].emplace_back();
        }

        uint8_t path_syms[MAX_WORD_LEN];
        auto insert_rec = [&](auto& self, uint32_t wid, const WordEntry& we, int pos, int cur_gap,
                              int plen, int dels_left, int max_d) -> void {
            if (pos == we.len) {
                if (plen >= 1 && plen <= MAX_WORD_LEN && cur_gap <= MAX_GAP) {
                    int n_del = we.len - plen;
                    float lw = we.log_uni + n_del * LP_DEL + plen * LP_KEEP;
                    auto& lt = by_plen[plen];
                    int u = 0;
                    for (int j = 0; j < plen; ++j) {
                        uint8_t sym = path_syms[j];
                        int nxt = lt.nodes[u].child[sym];
                        if (nxt < 0) {
                            nxt = (int)lt.nodes.size();
                            lt.nodes[u].child[sym] = nxt;
                            lt.nodes[u].active_syms.push_back(sym);
                            lt.nodes.emplace_back();
                            nterms[plen].emplace_back();
                        }
                        u = nxt;
                    }
                    // Keep best weight per (u, wid, g_tail)
                    auto& tv = nterms[plen][u];
                    for (auto& ex : tv) {
                        if (ex.wid == wid && ex.g_tail == (uint8_t)cur_gap) {
                            ex.log_w = logaddexp(ex.log_w, lw);
                            return;
                        }
                    }
                    if (tv.size() < 6) tv.push_back(LeafTerm{wid, (uint8_t)cur_gap, lw});
                }
                return;
            }
            // Keep we.runes[pos]
            if (cur_gap <= MAX_GAP) {
                path_syms[plen] = (uint8_t)(cur_gap * N_RUNES + we.runes[pos]);
                self(self, wid, we, pos + 1, 0, plen + 1, dels_left, max_d);
            }
            // Delete we.runes[pos]
            if (dels_left > 0 && cur_gap + 1 <= MAX_GAP) {
                self(self, wid, we, pos + 1, cur_gap + 1, plen, dels_left - 1, max_d);
            }
        };

        for (uint32_t wid = 0; wid < NW; ++wid) {
            const WordEntry& we = mb.words[wid];
            if (we.len < 1 || we.len > 15) continue;
            int max_d = (wid < 10000 && we.len <= 11) ? 3 : ((wid < 26000 && we.len <= 12) ? 2 : 1);
            max_d = std::min(max_d, (int)we.len - 1);
            insert_rec(insert_rec, wid, we, 0, 0, 0, max_d, max_d);
        }

        for (int L = 1; L <= MAX_WORD_LEN; ++L) {
            auto& lt = by_plen[L];
            lt.terms.clear();
            for (size_t u = 0; u < lt.nodes.size(); ++u) {
                lt.nodes[u].term_start = (uint32_t)lt.terms.size();
                lt.nodes[u].term_count = (uint32_t)nterms[L][u].size();
                for (const auto& tm : nterms[L][u]) lt.terms.push_back(tm);
            }
            if (lt.nodes.size() > 1) compute_Z(lt, 0);
            else lt.nodes[0].Z = -12.0f;
        }
    }
};

struct VDelHyp {
    int32_t p_node;
    uint32_t prev_p_wid, prev2_p_wid;
    uint32_t st_k_char;
    float score;
    uint8_t prev_g_tail;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <v5_orig.bin> <cipher.txt> <out_survivor_runes.txt>"
                  << " [--out-meta <meta.json>] [--beam 4096] [--atbash 0]\n";
        return 1;
    }
    std::string model_path = argv[1], cipher_path = argv[2], out_surv = argv[3], out_meta;
    int beam_w = 4096;
    bool atbash = false;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-meta" && i + 1 < argc) out_meta = argv[++i];
        else if (a == "--beam" && i + 1 < argc) beam_w = std::stoi(argv[++i]);
        else if (a == "--atbash" && i + 1 < argc) atbash = (std::stoi(argv[++i]) != 0);
    }

    auto t0 = std::chrono::steady_clock::now();
    ModelBundle mb; mb.load(model_path);
    FastBigramHash bghash; bghash.build(mb);
    FastTrigramHash tghash; tghash.build(mb);
    ParsedCipher pc = parse_cipher_file(cipher_path, atbash);
    const int T = (int)pc.C.size(), M = (int)pc.slots.size();

    TopCharArcs top_pf, top_pr, top_kf, top_kr;
    top_pf.build(mb.char_p_fwd); top_pr.build(mb.char_p_rev);
    top_kf.build(mb.char_k_fwd); top_kr.build(mb.char_k_rev);

    std::vector<std::array<float, N_RUNES>> F_post, B_post;
    {
        std::thread th([&]() { run_vdel_char_fb_dir(mb, top_pf, top_kf, pc, false, 1536, F_post); });
        run_vdel_char_fb_dir(mb, top_pr, top_kr, pc, true, 1536, B_post);
        th.join();
    }
    std::vector<std::array<float, N_RUNES>> L_guide(T);
    for (int t = 0; t < T; ++t) {
        float mx = NEG_INF;
        for (int p = 0; p < N_RUNES; ++p) {
            L_guide[t][p] = 0.50f * (F_post[t][p] + B_post[t][p]);
            mx = std::max(mx, L_guide[t][p]);
        }
        for (int p = 0; p < N_RUNES; ++p) L_guide[t][p] -= mx;
    }

    PSubseqTries pst;
    pst.build(mb, 38000);

    // Stage 2: 116-ary Subsequence Word-WFST + Contextual 7-Gram Key-Hole Marginalizer Beam
    std::vector<int> slot_of_t(T, 0), pos_in_slot(T, 0);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < pc.slots[m].len; ++j) { slot_of_t[pc.slots[m].start + j] = m; pos_in_slot[pc.slots[m].start + j] = j; }

    std::vector<VDelHyp> beam;
    beam.push_back(VDelHyp{0, UINT32_MAX, UINT32_MAX, 0u, 0.0f, 0});

    std::vector<std::vector<uint16_t>> back_par(T);
    std::vector<std::vector<uint8_t>> back_p(T);
    std::vector<std::vector<uint32_t>> back_wid(T);

    uint32_t hcap = 1;
    while ((int)hcap < beam_w * 512) hcap <<= 1;
    const uint32_t hmask = hcap - 1;
    std::vector<uint64_t> h_key(hcap, UINT64_MAX);
    std::vector<uint32_t> h_idx(hcap, 0), touched;
    struct Cand { VDelHyp h; int32_t par; uint8_t p; uint32_t wid; };
    std::vector<Cand> cands;
    cands.reserve(beam_w * 16);

    float step_best = NEG_INF;
    auto push_c = [&](const VDelHyp& nh, int32_t par, uint8_t p, uint32_t wid) {
        if (nh.score < step_best - 13.5f) return;
        if (touched.size() * 2 >= hcap && nh.score < step_best - 6.0f) return;
        if (nh.score > step_best) step_best = nh.score;
        uint64_t key = ((uint64_t)(uint32_t)(nh.p_node + 2) * 1315423911ULL) ^ ((uint64_t)(nh.prev_p_wid + 2) * 2654435761ULL)
                     ^ ((uint64_t)nh.st_k_char * 11400714819323198485ULL) ^ ((uint64_t)nh.prev_g_tail << 56);
        if (key == UINT64_MAX) key = 777ULL;
        uint32_t h = (uint32_t)((key * 11400714819323198485ULL) >> 32) & hmask;
        while (true) {
            if (h_key[h] == key) {
                uint32_t idx = h_idx[h];
                if (nh.score > cands[idx].h.score) cands[idx] = Cand{nh, par, p, wid};
                return;
            }
            if (h_key[h] == UINT64_MAX) {
                if (touched.size() + 64 >= hcap) return;
                uint32_t idx = (uint32_t)cands.size();
                h_key[h] = key; h_idx[h] = idx; touched.push_back(h);
                cands.push_back(Cand{nh, par, p, wid});
                return;
            }
            h = (h + 1) & hmask;
        }
    };

    auto step_key_across_holes = [&](uint32_t sk0, int D_holes, uint8_t ct, uint8_t cprev, bool has_prev,
                                     uint8_t p, uint32_t& out_sk) -> float {
        uint8_t ka = (ct + N_RUNES - p) % N_RUNES;
        if (D_holes <= 0) {
            if (has_prev && ct == cprev) return NEG_INF; // Strict non-doublet invariant!
            uint32_t nsk0;
            float lp0 = mb.char_k_fwd.step(sk0, ka, nsk0);
            if (has_prev) {
                uint8_t kb = (cprev + N_RUNES - p) % N_RUNES;
                uint32_t skb, nsk1;
                float lpb = mb.char_k_fwd.step(sk0, kb, skb);
                float lp1 = -3.3673f + lpb + mb.char_k_fwd.step(skb, ka, nsk1);
                if (lp1 > lp0) { out_sk = nsk1; return logaddexp(lp0, lp1); }
                out_sk = nsk0;
                return logaddexp(lp0, lp1);
            }
            out_sk = nsk0;
            return lp0;
        } else if (D_holes == 1) {
            const auto& tk = top_kf.top4[sk0];
            float best_lp = NEG_INF, sum_lp = NEG_INF;
            uint32_t best_sk = 0;
            for (int i = 0; i < 4; ++i) {
                uint32_t nsk;
                float v = tk[i].lp + mb.char_k_fwd.step(tk[i].nxt, ka, nsk);
                sum_lp = logaddexp(sum_lp, v);
                if (v > best_lp) { best_lp = v; best_sk = nsk; }
            }
            out_sk = best_sk;
            return sum_lp + 0.35f; // compensate top-4 mass truncation (~70% -> 100%)
        } else {
            uint32_t cur = sk0;
            float acc = 0.0f;
            for (int d = 0; d < std::min(D_holes, 4); ++d) {
                const auto& a0 = top_kf.top4[cur][0];
                acc += a0.lp + 0.95f;
                cur = a0.nxt;
            }
            acc += mb.char_k_fwd.step(cur, ka, out_sk);
            return acc;
        }
    };

    std::vector<int> ord;
    float best_final_norm = -99.0f;
    for (int t = 0; t < T; ++t) {
        const int m = slot_of_t[t], j = pos_in_slot[t];
        const auto& sl = pc.slots[m];
        const int Lp = sl.len;
        const bool is_last = (j == Lp - 1);
        const uint8_t ct = pc.C[t], cprev = (t >= 1) ? pc.C[t - 1] : 255;
        const bool has_prev = (t >= 1);

        step_best = NEG_INF; cands.clear();
        for (uint32_t h : touched) h_key[h] = UINT64_MAX;
        touched.clear();

        const bool has_trie = (Lp <= MAX_WORD_LEN && pst.by_plen[Lp].nodes.size() > 1);
        const auto* lt = has_trie ? &pst.by_plen[Lp] : nullptr;

        for (int hi = 0; hi < (int)beam.size(); ++hi) {
            const VDelHyp& h = beam[hi];
            if (h.score < -12.5f) continue;

            if (lt && h.p_node >= 0) {
                const auto& pnd = lt->nodes[h.p_node];
                for (uint8_t sym : pnd.active_syms) {
                    int g_here = sym / N_RUNES;
                    uint8_t p = (uint8_t)(sym % N_RUNES);
                    int D_holes = (t == 0) ? 0 : ((j == 0) ? (h.prev_g_tail + g_here) : g_here);
                    if (has_prev && ct == cprev && D_holes == 0) {
                        // Only whole-word deletion across boundary could rescue D_holes==0 at j==0
                        if (j == 0) D_holes = 1;
                        else continue;
                    }
                    float ww_pen = (has_prev && ct == cprev && j == 0 && (h.prev_g_tail + g_here) == 0) ? -3.91f : 0.0f;

                    uint32_t next_sk = 0;
                    float k_lp = step_key_across_holes(h.st_k_char, D_holes, ct, cprev, has_prev, p, next_sk);
                    if (k_lp <= -1e20f) continue;

                    int pnxt = pnd.child[sym];
                    const auto& cnd = lt->nodes[pnxt];
                    float p_push = (j == 0) ? cnd.Z : (cnd.Z - pnd.Z);
                    float g_bonus = 0.22f * std::max(L_guide[t][p], -6.0f);
                    float sc_mid = h.score + p_push + k_lp + g_bonus + ww_pen;

                    if (!is_last) {
                        if (cnd.active_syms.empty()) continue;
                        push_c(VDelHyp{pnxt, h.prev_p_wid, h.prev2_p_wid, next_sk, sc_mid, h.prev_g_tail}, hi, p, UINT32_MAX);
                    } else {
                        for (uint32_t ti = 0; ti < cnd.term_count; ++ti) {
                            const auto& tm = lt->terms[cnd.term_start + ti];
                            const WordEntry& we = mb.words[tm.wid];
                            float comp = (tm.log_w - cnd.Z);
                            if (m == 0 || sl.is_sent_start) comp += (we.log_sent_start - we.log_uni);
                            else if (h.prev_p_wid != UINT32_MAX) comp += word_lm_delta(mb, bghash, tghash, h.prev2_p_wid, h.prev_p_wid, tm.wid);
                            comp += (sl.is_period ? we.log_period_bonus : we.log_hyphen_bonus);
                            uint32_t np2 = sl.is_period ? UINT32_MAX : h.prev_p_wid;
                            uint32_t np1 = sl.is_period ? UINT32_MAX : tm.wid;
                            push_c(VDelHyp{0, np1, np2, next_sk, sc_mid + comp, tm.g_tail}, hi, p, tm.wid);
                        }
                    }
                }
            }

            // OOV fallback
            if ((j == 0 && h.p_node == 0) || (j > 0 && h.p_node == -1)) {
                for (int p = 0; p < N_RUNES; ++p) {
                    if (L_guide[t][p] < -3.8f) continue;
                    int D_holes = (has_prev && ct == cprev) ? 1 : (j == 0 ? h.prev_g_tail : 0);
                    uint32_t next_sk = 0;
                    float k_lp = step_key_across_holes(h.st_k_char, D_holes, ct, cprev, has_prev, (uint8_t)p, next_sk);
                    if (k_lp <= -1e20f) continue;
                    float sc_o = h.score - 3.65f + k_lp + 0.30f * L_guide[t][p];
                    if (is_last) {
                        uint32_t np2 = sl.is_period ? UINT32_MAX : h.prev_p_wid;
                        push_c(VDelHyp{0, UINT32_MAX, np2, next_sk, sc_o - 2.6f, 0}, hi, (uint8_t)p, UINT32_MAX);
                    } else {
                        push_c(VDelHyp{-1, h.prev_p_wid, h.prev2_p_wid, next_sk, sc_o, h.prev_g_tail}, hi, (uint8_t)p, UINT32_MAX);
                    }
                }
            }
        }

        int nc = (int)cands.size(), keep = std::min(nc, beam_w);
        ord.resize(nc);
        for (int i = 0; i < nc; ++i) ord[i] = i;
        if (nc > beam_w)
            std::nth_element(ord.begin(), ord.begin() + beam_w, ord.end(), [&](int a, int b) { return cands[a].h.score > cands[b].h.score; });
        float bmx = NEG_INF;
        for (int i = 0; i < keep; ++i) bmx = std::max(bmx, cands[ord[i]].h.score);
        if (t == 0) best_final_norm = 0.0f;
        best_final_norm += bmx;

        beam.resize(keep); back_par[t].resize(keep); back_p[t].resize(keep); back_wid[t].resize(keep);
        for (int i = 0; i < keep; ++i) {
            const auto& c = cands[ord[i]];
            beam[i] = c.h; beam[i].score -= bmx;
            back_par[t][i] = (uint16_t)c.par; back_p[t][i] = c.p; back_wid[t][i] = c.wid;
        }
    }

    int best_i = 0;
    for (int i = 1; i < (int)beam.size(); ++i) if (beam[i].score > beam[best_i].score) best_i = i;
    std::vector<uint8_t> P_surv(T, 0);
    std::vector<uint32_t> slot_wids(M, UINT32_MAX);
    int cur = best_i;
    for (int t = T - 1; t >= 0; --t) {
        P_surv[t] = back_p[t][cur];
        if (pos_in_slot[t] == pc.slots[slot_of_t[t]].len - 1) slot_wids[slot_of_t[t]] = back_wid[t][cur];
        cur = back_par[t][cur];
    }

    std::ofstream out(out_surv, std::ios::binary);
    for (int m = 0; m < M; ++m) {
        const auto& sl = pc.slots[m];
        for (int j = 0; j < sl.len; ++j) out << gp_rune_utf8(P_surv[sl.start + j]);
        out << (sl.is_period ? "." : "-");
        if ((m + 1) % 12 == 0) out << "\n";
    }
    out << "\n";

    if (!out_meta.empty()) {
        std::ofstream om(out_meta, std::ios::binary);
        om << std::fixed << std::setprecision(5);
        om << "{\n  \"T\": " << T << ", \"M\": " << M
           << ", \"joint_score_per_rune\": " << (best_final_norm / std::max(1, T))
           << ", \"elapsed_sec\": " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
           << ",\n  \"survivor_P\": [";
        for (int t = 0; t < T; ++t) { if (t) om << ","; om << (int)P_surv[t]; }
        om << "],\n  \"restored_words_gp\": [";
        for (int m = 0; m < M; ++m) {
            if (m) om << ", ";
            om << "\"";
            uint32_t wid = slot_wids[m];
            if (wid != UINT32_MAX && wid < mb.words.size()) {
                for (int j = 0; j < mb.words[wid].len; ++j) om << gp_trans(mb.words[wid].runes[j]);
            } else {
                const auto& sl = pc.slots[m];
                for (int j = 0; j < sl.len; ++j) om << gp_trans(P_surv[sl.start + j]);
            }
            om << "\"";
        }
        om << "]\n}\n";
    }
    return 0;
}
