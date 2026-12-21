// Stage 2 Wave 2B: 100% Space-Blind Continuous Dual-Trie Subsequence & V-SILENT (m=35..36) WFST Engine
// Both P and K are continuous unspaced dictionary word streams (ignoring printed '-' and '.' on LP2!).
// Supports English, Classical Latin, Original German, and Word-Compound Classical Pinyin lexicons.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static constexpr int N_R = 29;
static constexpr float NEG = -1e30f;

static inline float lse(float a, float b) {
    if (a <= -1e20f) return b;
    if (b <= -1e20f) return a;
    float mx = (a > b) ? a : b;
    float df = (a > b) ? (b - a) : (a - b);
    return (df < -30.0f) ? mx : (mx + std::log1p(std::exp(df)));
}

struct CompactLexTrie {
    struct Arc { uint8_t r; int32_t dst; float push_z; };
    struct Term { uint32_t wid; float log_uni; };
    struct Node {
        uint32_t arc_start = 0; uint8_t arc_cnt = 0;
        uint32_t term_start = 0; uint8_t term_cnt = 0;
        float Z = NEG;
        uint8_t top_r[5]{}; int32_t top_dst[5]{}; uint8_t top_cnt = 0;
    };
    std::vector<Node> nodes;
    std::vector<Arc> arcs;
    std::vector<Term> terms;
    std::vector<std::string> surfaces;
    std::array<float, N_R> char_uni{};

    static float comp_z(std::vector<Node>& nds, std::vector<Arc>& as, const std::vector<Term>& ts, int u) {
        float z = NEG;
        for (uint8_t ti = 0; ti < nds[u].term_cnt; ++ti) z = lse(z, ts[nds[u].term_start + ti].log_uni);
        for (uint8_t ai = 0; ai < nds[u].arc_cnt; ++ai) {
            int c = as[nds[u].arc_start + ai].dst;
            float cz = comp_z(nds, as, ts, c);
            as[nds[u].arc_start + ai].push_z = cz;
            z = lse(z, cz);
        }
        nds[u].Z = z;
        // Cache top-5 highest-Z children for fast unobserved-hole marginalization
        std::vector<std::pair<float, int>> ord;
        for (uint8_t ai = 0; ai < nds[u].arc_cnt; ++ai) ord.push_back({as[nds[u].arc_start + ai].push_z, (int)ai});
        std::sort(ord.begin(), ord.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        int kp = std::min((int)ord.size(), 5);
        nds[u].top_cnt = (uint8_t)kp;
        for (int i = 0; i < kp; ++i) {
            const auto& a = as[nds[u].arc_start + ord[i].second];
            nds[u].top_r[i] = a.r;
            nds[u].top_dst[i] = a.dst;
        }
        return z;
    }

    void load_tsv(const std::string& path) {
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open lexicon: " << path << "\n"; std::exit(1); }
        struct Tmp { std::vector<std::pair<uint8_t, int>> ch; std::vector<Term> tm; };
        std::vector<Tmp> tmp(1);
        surfaces.clear();
        std::array<double, N_R> c_cnt{};
        c_cnt.fill(1.0);

        int L = 0; float lu = 0.0f; std::string surf;
        while (in >> surf >> lu >> L) {
            std::vector<uint8_t> rs(L);
            for (int i = 0; i < L; ++i) { int v; in >> v; rs[i] = (uint8_t)v; }
            if (L < 1 || L > 20) continue;
            uint32_t wid = (uint32_t)surfaces.size();
            surfaces.push_back(surf);
            double p_w = std::exp((double)lu);
            for (uint8_t r : rs) if (r < N_R) c_cnt[r] += p_w;

            int u = 0;
            for (uint8_t r : rs) {
                int nxt = -1;
                for (const auto& kv : tmp[u].ch) if (kv.first == r) { nxt = kv.second; break; }
                if (nxt < 0) {
                    nxt = (int)tmp.size();
                    tmp[u].ch.push_back({r, nxt});
                    tmp.emplace_back();
                }
                u = nxt;
            }
            if (tmp[u].tm.size() < 4) tmp[u].tm.push_back(Term{wid, lu});
        }
        double tot_c = 0.0;
        for (double v : c_cnt) tot_c += v;
        for (int r = 0; r < N_R; ++r) char_uni[r] = (float)std::log(c_cnt[r] / tot_c);

        nodes.assign(tmp.size(), Node{});
        arcs.clear(); terms.clear();
        for (size_t u = 0; u < tmp.size(); ++u) {
            std::sort(tmp[u].ch.begin(), tmp[u].ch.end());
            nodes[u].arc_start = (uint32_t)arcs.size();
            nodes[u].arc_cnt = (uint8_t)tmp[u].ch.size();
            for (const auto& kv : tmp[u].ch) arcs.push_back(Arc{kv.first, kv.second, NEG});
            nodes[u].term_start = (uint32_t)terms.size();
            nodes[u].term_cnt = (uint8_t)tmp[u].tm.size();
            for (const auto& tm : tmp[u].tm) terms.push_back(tm);
        }
        if (!nodes.empty()) comp_z(nodes, arcs, terms, 0);
    }

    inline int find_child(int u, uint8_t r) const {
        const auto& nd = nodes[u];
        for (uint8_t i = 0; i < nd.arc_cnt; ++i) {
            const auto& a = arcs[nd.arc_start + i];
            if (a.r == r) return a.dst;
        }
        return -1;
    }
};

struct SBHyp {
    int32_t up, uk;
    float sc;
};

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <p_lex.txt> <k_lex.txt> <cipher_ints.txt> <out.json>"
                  << " [--mode VDELETE|VSILENT35|VSILENT36] [--rel 0|1] [--atbash 0|1] [--beam 2048]\n";
        return 1;
    }
    std::string p_lex_p = argv[1], k_lex_p = argv[2], cip_p = argv[3], out_p = argv[4];
    std::string mode = "VDELETE";
    int rel = 0, beam_w = 2048;
    bool atbash = false;
    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--rel" && i + 1 < argc) rel = std::stoi(argv[++i]);
        else if (a == "--atbash" && i + 1 < argc) atbash = (std::stoi(argv[++i]) != 0);
        else if (a == "--beam" && i + 1 < argc) beam_w = std::stoi(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    CompactLexTrie plex, klex;
    plex.load_tsv(p_lex_p);
    klex.load_tsv(k_lex_p);

    std::vector<uint8_t> C;
    {
        std::ifstream fc(cip_p);
        int v;
        while (fc >> v) {
            if (v >= 0 && v < N_R) C.push_back((uint8_t)(atbash ? (28 - v) : v));
        }
    }
    const int T = (int)C.size();
    const int M = (mode == "VSILENT36") ? 36 : ((mode == "VSILENT35") ? 35 : 29);
    const float q_drop = (M > 29) ? ((M - 29.0f) / (float)M) : 0.187f;
    const float lp_keep = std::log(1.0f - q_drop);
    const float lp_del = std::log(q_drop);
    const float hole_comp = 1.95f; // marginalization over unobserved P & K symbols

    // Advance single trie by rune r (with word completion back to root 0 + OOV fallback at root)
    auto step_trie = [](const CompactLexTrie& lx, int u, uint8_t r, std::vector<std::pair<int32_t, float>>& out) {
        out.clear();
        if (r == 29) {
            // Explicit word-space symbol in V-SILENT mode (valid at root 0!)
            if (u == 0) out.push_back({0, -0.15f});
            return;
        }
        int nxt = lx.find_child(u, r);
        if (nxt >= 0) {
            const auto& nnd = lx.nodes[nxt];
            float push = nnd.Z - lx.nodes[u].Z;
            if (nnd.arc_cnt > 0) out.push_back({nxt, push});
            if (nnd.term_cnt > 0) {
                float best_t = NEG;
                for (uint8_t ti = 0; ti < nnd.term_cnt; ++ti)
                    best_t = std::max(best_t, lx.terms[nnd.term_start + ti].log_uni);
                float comp = (best_t - nnd.Z + lx.nodes[0].Z);
                out.push_back({0, push + comp});
            }
        } else if (u == 0 && r < N_R) {
            out.push_back({0, lx.char_uni[r] - 2.35f});
        }
    };

    auto step_hole_trie = [&](const CompactLexTrie& lx, int u, std::vector<std::pair<int32_t, float>>& out) {
        out.clear();
        if (M > 29 && u == 0) out.push_back({0, -1.65f}); // silent space symbol 29 at word boundary!
        const auto& nd = lx.nodes[u];
        int lim = std::min((int)nd.top_cnt, 3);
        std::vector<std::pair<int32_t, float>> tmp_s;
        for (int i = 0; i < lim; ++i) {
            step_trie(lx, u, nd.top_r[i], tmp_s);
            for (const auto& kv : tmp_s) out.push_back(kv);
        }
    };

    std::vector<SBHyp> beam;
    beam.push_back(SBHyp{0, 0, 0.0f});

    uint32_t hcap = 1;
    while ((int)hcap < beam_w * 32) hcap <<= 1;
    const uint32_t hmask = hcap - 1;
    std::vector<uint64_t> h_key(hcap, UINT64_MAX);
    std::vector<uint32_t> h_idx(hcap, 0), touched;
    struct Cand { SBHyp h; int32_t par; uint8_t p; };
    std::vector<Cand> cands;
    cands.reserve(beam_w * 16);

    std::vector<std::vector<uint16_t>> back_par(T);
    std::vector<std::vector<uint8_t>> back_p(T);
    std::vector<double> entropy_acc(T, 0.0);

    float step_best = NEG;
    auto push_c = [&](int32_t up, int32_t uk, float sc, int32_t par, uint8_t p) {
        if (sc < step_best - 12.0f) return;
        if (touched.size() * 2 >= hcap && sc < step_best - 5.0f) return;
        if (sc > step_best) step_best = sc;
        uint64_t key = ((uint64_t)(uint32_t)up << 32) | (uint32_t)uk;
        uint32_t h = (uint32_t)((key * 11400714819323198485ULL) >> 32) & hmask;
        while (true) {
            if (h_key[h] == key) {
                uint32_t idx = h_idx[h];
                if (sc > cands[idx].h.sc) cands[idx] = Cand{SBHyp{up, uk, sc}, par, p};
                return;
            }
            if (h_key[h] == UINT64_MAX) {
                if (touched.size() + 64 >= hcap) return;
                uint32_t idx = (uint32_t)cands.size();
                h_key[h] = key; h_idx[h] = idx; touched.push_back(h);
                cands.push_back(Cand{SBHyp{up, uk, sc}, par, p});
                return;
            }
            h = (h + 1) & hmask;
        }
    };

    std::vector<std::pair<int32_t, float>> ps_out, ks_out, ph_out, kh_out;
    std::vector<int> ord;
    double total_ll = 0.0;

    for (int t = 0; t < T; ++t) {
        uint8_t ct = C[t];
        bool is_dbl = (t >= 1 && ct == C[t - 1]);
        step_best = NEG; cands.clear();
        for (uint32_t h : touched) h_key[h] = UINT64_MAX;
        touched.clear();

        int p_max_sym = (M > 29) ? 30 : 29; // in V-SILENT, plaintext space=29 can encipher with K to printed rune < 29!

        for (int bi = 0; bi < (int)beam.size(); ++bi) {
            const auto& bh = beam[bi];
            if (bh.sc < -11.0f) continue;

            // 1. D = 0 holes (forbidden on printed doublet)
            if (!is_dbl) {
                const auto& pnd = plex.nodes[bh.up];
                auto try_p_sym = [&](uint8_t p_sym) {
                    step_trie(plex, bh.up, p_sym, ps_out);
                    if (ps_out.empty()) return;
                    int k_req = (rel == 0) ? ((ct + M - p_sym) % M) : ((p_sym + M - ct) % M);
                    if (k_req >= 30 || (M == 29 && k_req >= 29)) return;
                    step_trie(klex, bh.uk, (uint8_t)k_req, ks_out);
                    if (ks_out.empty()) return;
                    for (const auto& pv : ps_out)
                        for (const auto& kv : ks_out)
                            push_c(pv.first, kv.first, bh.sc + lp_keep + pv.second + kv.second, bi, p_sym < 29 ? p_sym : 0);
                };
                if (bh.up > 0) {
                    for (uint8_t ai = 0; ai < pnd.arc_cnt; ++ai) try_p_sym(plex.arcs[pnd.arc_start + ai].r);
                } else {
                    for (int p = 0; p < p_max_sym; ++p) try_p_sym((uint8_t)p);
                }
            }

            // 2. D = 1 unobserved deleted / silent symbol pair before t
            if (bh.sc >= -8.5f) {
                step_hole_trie(plex, bh.up, ph_out);
                step_hole_trie(klex, bh.uk, kh_out);
                for (const auto& ph : ph_out) {
                    for (const auto& kh : kh_out) {
                        float base1 = bh.sc + lp_del + lp_keep + hole_comp + ph.second + kh.second;
                        if (base1 < step_best - 10.5f) continue;
                        const auto& pnd1 = plex.nodes[ph.first];
                        int lim_p = (ph.first > 0) ? (int)pnd1.arc_cnt : p_max_sym;
                        for (int idx = 0; idx < lim_p; ++idx) {
                            uint8_t p_sym = (ph.first > 0) ? plex.arcs[pnd1.arc_start + idx].r : (uint8_t)idx;
                            int k_req = (rel == 0) ? ((ct + M - p_sym) % M) : ((p_sym + M - ct) % M);
                            if (k_req >= 30 || (M == 29 && k_req >= 29)) continue;
                            step_trie(plex, ph.first, p_sym, ps_out);
                            if (ps_out.empty()) continue;
                            step_trie(klex, kh.first, (uint8_t)k_req, ks_out);
                            for (const auto& pv : ps_out)
                                for (const auto& kv : ks_out)
                                    push_c(pv.first, kv.first, base1 + pv.second + kv.second, bi, p_sym < 29 ? p_sym : 0);
                        }
                    }
                }
            }
        }

        int nc = (int)cands.size(), keep = std::min(nc, beam_w);
        if (keep == 0) {
            beam.assign(1, SBHyp{0, 0, 0.0f});
            back_par[t].assign(1, 0); back_p[t].assign(1, 0);
            total_ll += -8.0;
            continue;
        }
        ord.resize(nc);
        for (int i = 0; i < nc; ++i) ord[i] = i;
        if (nc > beam_w)
            std::nth_element(ord.begin(), ord.begin() + beam_w, ord.end(), [&](int a, int b) { return cands[a].h.sc > cands[b].h.sc; });
        float bmx = NEG;
        for (int i = 0; i < keep; ++i) bmx = std::max(bmx, cands[ord[i]].h.sc);
        total_ll += (double)bmx;

        std::array<float, N_R> pm{}; pm.fill(NEG);
        beam.resize(keep); back_par[t].resize(keep); back_p[t].resize(keep);
        for (int i = 0; i < keep; ++i) {
            const auto& c = cands[ord[i]];
            beam[i] = c.h; beam[i].sc -= bmx;
            back_par[t][i] = (uint16_t)c.par; back_p[t][i] = c.p;
            pm[c.p] = lse(pm[c.p], beam[i].sc);
        }
        float z_m = NEG;
        for (int r = 0; r < N_R; ++r) z_m = lse(z_m, pm[r]);
        double h_t = 0.0;
        for (int r = 0; r < N_R; ++r) {
            if (pm[r] > z_m - 15.0f) {
                double pr = std::exp((double)(pm[r] - z_m));
                h_t -= pr * std::log(std::max(pr, 1e-12));
            }
        }
        entropy_acc[t] = h_t;
    }

    int best_i = 0;
    for (int i = 1; i < (int)beam.size(); ++i) if (beam[i].sc > beam[best_i].sc) best_i = i;
    std::vector<uint8_t> P_dec(T, 0);
    int cur = best_i;
    for (int t = T - 1; t >= 0; --t) {
        P_dec[t] = back_p[t][cur];
        cur = back_par[t][cur];
    }
    double mean_h = 0.0;
    for (double v : entropy_acc) mean_h += v;
    mean_h /= std::max(1, T);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ofstream fo(out_p, std::ios::binary);
    fo << std::fixed << std::setprecision(5);
    fo << "{\"T\":" << T << ",\"mode\":\"" << mode << "\",\"rel\":" << rel << ",\"atbash\":" << (atbash ? 1 : 0)
       << ",\"ll_per_rune\":" << (total_ll / std::max(1, T))
       << ",\"mean_posterior_entropy\":" << mean_h
       << ",\"elapsed_sec\":" << elapsed << ",\"decoded_P\":[";
    for (int t = 0; t < T; ++t) { if (t) fo << ","; fo << (int)P_dec[t]; }
    fo << "]}\n";
    return 0;
}
