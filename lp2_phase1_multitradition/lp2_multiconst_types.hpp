// Shared Types, LM Loader, and Task Preparation for Air-Gapped 32-Core LP2 Multi-Construction Scanner
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr int GP_PRIMES[29] = {
    2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109
};

struct ProfileLM {
    float U29[29];
    float B29[5][29][29];
    float U30[30];
    float B30[5][30][30];
};

struct StreamSpan {
    int id;
    uint32_t start;
    uint32_t length;
};

struct ModeSpec {
    int mode_id, construction, M, kmap, rel, atbash, profile, f_arc;
};

struct Hit {
    float score_per_rune, score_total, z_full, pre_score;
    uint32_t key_offset, key_end;
    int stream_id;
    std::vector<int> plain_idx;
};

struct Query {
    std::string id;
    std::vector<int> cipher;
};

struct AnchorRef {
    int stream_idx;
    uint32_t offset;
};

static inline bool load_lm(const std::string& path, ProfileLM prof[2]) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    uint32_t ver = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    if (std::memcmp(magic, "LP2L", 4) != 0 || ver != 2) return false;
    for (int p = 0; p < 2; ++p) {
        f.read(reinterpret_cast<char*>(prof[p].U29), sizeof(prof[p].U29));
        f.read(reinterpret_cast<char*>(prof[p].B29), sizeof(prof[p].B29));
        f.read(reinterpret_cast<char*>(prof[p].U30), sizeof(prof[p].U30));
        f.read(reinterpret_cast<char*>(prof[p].B30), sizeof(prof[p].B30));
    }
    return static_cast<bool>(f);
}

static inline std::vector<StreamSpan> extract_streams(const std::vector<uint8_t>& blob) {
    std::vector<StreamSpan> out;
    uint32_t n = static_cast<uint32_t>(blob.size()), i = 0;
    int sid = 0;
    while (i < n) {
        while (i < n && blob[i] >= 29) ++i;
        if (i >= n) break;
        uint32_t s = i;
        while (i < n && blob[i] < 29) ++i;
        if (i - s >= 32) out.push_back({sid, s, i - s});
        ++sid;
    }
    return out;
}

struct PreparedTask {
    int L, L_pre1, L_pre2, A;
    double mu;
    int step_off[256];
    uint8_t is_f_raw[256], C[256], DEC[256][32];
    float Uf[32], Wf[5][32][32];
    int16_t U16[32], W16[5][32][32];
    int16_t p_del1, p_del2, p_del3, p_keep;
    float pf_del1, pf_del2, pf_del3, pf_del4, pf_keep, pf_clash;
};

static inline int16_t to_i16(float x) {
    int v = static_cast<int>(std::lrintf(x * 64.0f));
    return static_cast<int16_t>(std::max(-16000, std::min(16000, v)));
}

static inline void prepare_task(const Query& q, const ModeSpec& m, const ProfileLM& lm, PreparedTask& T) {
    T.L = std::min(static_cast<int>(q.cipher.size()), 240);
    T.L_pre1 = std::min(T.L, 38);
    T.L_pre2 = (T.L >= 84) ? 38 : 0;
    T.A = (m.construction == 4) ? 30 : 29;

    if (m.construction == 0) T.mu = m.f_arc ? 0.995 : 1.029;
    else if (m.construction == 1) T.mu = m.f_arc ? 1.022 : 1.058;
    else if (m.construction == 2) T.mu = m.f_arc ? 0.940 : 0.971;
    else if (m.construction == 3) T.mu = 1.274;
    else T.mu = (static_cast<double>(m.M) / 29.0) * (static_cast<double>(m.M) / (m.M - 1.0));

    for (int s = 0; s < 256; ++s) T.step_off[s] = static_cast<int>(std::lrint(T.mu * s));

    for (int i = 0; i < T.L; ++i) {
        int c = q.cipher[i];
        T.is_f_raw[i] = (c == 0) ? 1 : 0;
        T.C[i] = static_cast<uint8_t>(m.atbash ? (28 - c) : c);
        for (int raw = 0; raw < 29; ++raw) {
            int k = (m.construction == 4 && m.kmap == 1) ? (GP_PRIMES[raw] % m.M) : raw;
            int p = (m.rel == 0) ? ((T.C[i] + m.M - k) % m.M)
                  : (m.rel == 1) ? ((T.C[i] + k) % m.M)
                                 : ((k + m.M - T.C[i]) % m.M);
            T.DEC[i][raw] = static_cast<uint8_t>(p);
        }
        for (int raw = 29; raw < 32; ++raw) T.DEC[i][raw] = 31;
    }

    std::memset(T.Uf, 0, sizeof(T.Uf));
    std::memset(T.Wf, 0, sizeof(T.Wf));
    std::memset(T.U16, 0, sizeof(T.U16));
    std::memset(T.W16, 0, sizeof(T.W16));

    for (int b = 0; b < T.A; ++b) {
        float u = (T.A == 30) ? lm.U30[b] : lm.U29[b];
        T.Uf[b] = u;
        T.U16[b] = to_i16(u);
        for (int d = 0; d < 5; ++d) {
            for (int a = 0; a < T.A; ++a) {
                float w = u + ((T.A == 30) ? lm.B30[d][a][b] : lm.B29[d][a][b]);
                T.Wf[d][a][b] = w;
                T.W16[d][a][b] = to_i16(w);
            }
        }
    }

    float q_drop = (m.construction == 4) ? (static_cast<float>(m.M - 29) / m.M) : 0.187f;
    float q_keep = 1.0f - q_drop;
    T.pf_keep = std::log(q_keep);
    T.pf_del1 = std::log(q_drop * q_keep);
    T.pf_del2 = std::log(q_drop * q_drop * q_keep);
    T.pf_del3 = std::log(q_drop * q_drop * q_drop * q_keep);
    T.pf_del4 = std::log(q_drop * q_drop * q_drop * q_drop * q_keep);
    T.pf_clash = (m.construction >= 3) ? T.pf_keep : -0.207f;

    T.p_keep = to_i16(T.pf_keep);
    T.p_del1 = to_i16(T.pf_del1);
    T.p_del2 = to_i16(T.pf_del2);
    T.p_del3 = to_i16(T.pf_del3);
}

static inline void insert_top_hit(std::vector<Hit>& top, const Hit& h, int max_k) {
    for (auto& e : top) {
        if (e.stream_id == h.stream_id &&
            std::abs(static_cast<int64_t>(e.key_offset) - static_cast<int64_t>(h.key_offset)) < 40) {
            if (h.score_per_rune > e.score_per_rune) e = h;
            std::sort(top.begin(), top.end(), [](const Hit& a, const Hit& b) {
                return a.score_per_rune > b.score_per_rune;
            });
            return;
        }
    }
    if (static_cast<int>(top.size()) < max_k) top.push_back(h);
    else if (h.score_per_rune > top.back().score_per_rune) top.back() = h;
    else return;
    std::sort(top.begin(), top.end(), [](const Hit& a, const Hit& b) {
        return a.score_per_rune > b.score_per_rune;
    });
}
