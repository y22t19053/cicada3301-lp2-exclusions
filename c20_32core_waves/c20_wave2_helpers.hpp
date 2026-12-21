#pragma once
// c20_wave2_32core.cpp - 32-Core AVX2 OpenMP Wave-2 Cryptanalysis Engine for Cicada 3301 C20 (Tiers 2 & 3)
// Compile: cl.exe /nologo /utf-8 /O2 /arch:AVX2 /openmp /EHsc /std:c++17 c20_wave2_32core.cpp /Fe:c20_wave2_32core.exe

#include "c20_wave2_decoders.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <omp.h>
#include <random>

struct CandKey {
    float sc;
    int kind;   // family subtype
    int id1;    // word_idx / offset / param1
    int id2;    // phase / step / word2_idx
    int id3;    // extra param (sign / mode / k0)
};

static inline void push_topk(std::vector<CandKey> &v, const CandKey &c, size_t K) {
    if (v.size() < K) {
        v.push_back(c);
        if (v.size() == K) {
            std::make_heap(v.begin(), v.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
        }
    } else if (c.sc > v.front().sc) {
        std::pop_heap(v.begin(), v.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
        v.back() = c;
        std::push_heap(v.begin(), v.end(), [](const CandKey &a, const CandKey &b) { return a.sc > b.sc; });
    }
}

static void save_wave2_hit(const std::string &prefix, const std::vector<uint8_t> &P, const std::string &tag, int verdict, int aligned, int slide) {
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
    fm << "{\n  \"tag\": \"" << tag << "\",\n"
       << "  \"verdict_exit\": " << verdict << ",\n"
       << "  \"plaintext_len\": " << P.size() << ",\n"
       << "  \"aligned_blocks\": " << aligned << ",\n"
       << "  \"first_slide_pos\": " << slide << ",\n"
       << "  \"sha256\": \"" << sha256_fast::to_hex(sha256_fast::hash_runes_2digit(P.data(), P.size())) << "\",\n"
       << "  \"preview\": \"";
    for (size_t i = 0; i < std::min<size_t>(180, P.size()); i++) fm << LAT[P[i]];
    fm << "\"\n}\n";
}

// Reconstruct key stream for Stage 1 & Stage 3 candidates
static void build_dict_key(
    const std::vector<DictWord> &dict, const CandKey &ck, std::vector<uint8_t> &K, int need_len
) {
    K.resize(need_len);
    const auto &w1 = dict[ck.id1].idx;
    int p1 = (int)w1.size();
    if (ck.kind == 1) { // Per-rune progressive: KW[(j+ph)%p] + s*j
        int ph = ck.id2 / 29, s = ck.id2 % 29;
        for (int j = 0; j < need_len; j++) K[j] = (uint8_t)((w1[(j + ph) % p1] + s * j) % 29);
    } else if (ck.kind == 2) { // ACA per-period progressive: KW[(j+ph)%p] + s*(j/p)
        int ph = ck.id2 / 29, s = ck.id2 % 29;
        for (int j = 0; j < need_len; j++) K[j] = (uint8_t)((w1[(j + ph) % p1] + s * (j / p1)) % 29);
    } else if (ck.kind == 3) { // Running-sum: K[j] = (K[j-1] + KW[(j+ph)%p]) % 29, K[0] = (KW[ph] + k0_off) % 29
        int ph = ck.id2 / 29, k0 = ck.id2 % 29;
        K[0] = (uint8_t)((w1[ph % p1] + k0) % 29);
        for (int j = 1; j < need_len; j++) K[j] = (uint8_t)((K[j - 1] + w1[(j + ph) % p1]) % 29);
    } else if (ck.kind == 4) { // Two-keyword compound: KW1[j%p1] + KW2[j%p2]
        const auto &w2 = dict[ck.id2].idx;
        int p2 = (int)w2.size();
        for (int j = 0; j < need_len; j++) K[j] = (uint8_t)((w1[j % p1] + w2[j % p2]) % 29);
    }
}

// Check a Tier-3 candidate key under BOTH f_pen=-3.85 and f_pen=-2.65
static int test_tier3_key(
    const TierBundle &tb, const std::vector<uint8_t> &K, int a_mul, int b_sign,
    const GP29LM &lm, const std::string &tag, std::atomic<int> &hits_found, std::mutex &io_mtx
) {
    for (float fp : {-3.85f, -2.65f}) {
        auto P = beam_decode_coin_f(tb.C, K.data(), (int)K.size(), a_mul, b_sign, lm, fp, 320);
        int al = 0, sl = -1;
        int vd = tb.check_all_alignments(P, al, sl);
        if (vd == 0 || vd == 2) {
            std::lock_guard<std::mutex> lk(io_mtx);
            int hid = ++hits_found;
            std::cout << "\n[!!! SHA-256 HIT #" << hid << " !!!] " << tag << " verdict=exit_" << vd
                      << " aligned=" << al << " slide=" << sl << " f_pen=" << fp << std::endl;
            save_wave2_hit("HIT_WAVE2_T" + std::to_string(tb.tier) + "_" + std::to_string(hid), P, tag, vd, al, sl);
            return vd;
        }
    }
    return 1;
}

