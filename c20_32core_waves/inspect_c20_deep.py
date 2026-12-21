#!/usr/bin/env python3
"""
inspect_c20_deep.py — Exact statistical X-ray comparing Tier 1 (known: MARIGOLD p=8 + strict + F),
Tier 2 (C17 space), and Tier 3 (2013-era Cicada hand-plausible cipher).
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402
import skipdecode as sk      # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29


def english_unigram():
    p = CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt"
    txt = p.read_text(encoding="utf-8", errors="ignore")[:1200000]
    cnt = [0] * N
    for m in re.finditer(r"[A-Za-z]+", txt):
        for r in sk.eng_to_idx(m.group().lower()):
            cnt[r] += 1
    tot = sum(cnt)
    return [c / tot for c in cnt]


def conv29(f, g, sign=1):
    out = [0.0] * N
    for i in range(N):
        for j in range(N):
            out[(i + sign * j) % N] += f[i] * g[j]
    return out


def chi2_against(counts, probs):
    tot = sum(counts)
    return sum((counts[i] - tot * probs[i]) ** 2 / (tot * probs[i]) for i in range(N))


def analyze_tier(t: int, fp):
    raw = (CICADA / "challenges" / "c20" / f"tier{t}.txt").read_text(encoding="utf-8")
    runes = gp.runes_to_indices(raw)
    n = len(runes)
    cnt = [0] * N
    for r in runes:
        cnt[r] += 1

    # Words & sentences (strip / and % line wraps cleanly)
    # Note: in LP transcription, '/' at end of line without '-' wraps inside a word, '-/' wraps between words
    pages = raw.split("%")
    clean = raw.replace("\r", "").replace("\n", "").replace("/", "").replace("%", "")
    sents = [s for s in clean.split(".") if s]
    words = [w for s in sents for w in s.split("-") if w]
    wlens = [len(gp.runes_to_indices(w)) for w in words]
    wlen_hist = Counter(wlens)

    doublets = [i for i in range(n - 1) if runes[i] == runes[i + 1]]
    lag2_eq = sum(1 for i in range(n - 2) if runes[i] == runes[i + 2])
    lag3_eq = sum(1 for i in range(n - 3) if runes[i] == runes[i + 3])

    f_plus = conv29(fp, fp, +1)
    f_minus = conv29(fp, fp, -1)
    u29 = [1.0 / N] * N

    # Lag-IoC scan L=1..200
    best_lags = []
    for L in range(1, 201):
        eq = sum(1 for i in range(n - L) if runes[i] == runes[i + L])
        rate = eq / (n - L)
        z = (eq - (n - L) / N) / math.sqrt((n - L) * (1 / N) * (1 - 1 / N))
        best_lags.append((z, L, eq, round(rate, 4)))
    best_lags.sort(reverse=True)

    # Difference distribution d_i = (C_{i+1} - C_i) mod 29
    dcnt = [0] * N
    for i in range(n - 1):
        dcnt[(runes[i + 1] - runes[i]) % N] += 1
    d_nonzero = [dcnt[k] for k in range(1, N)]
    tot_nz = sum(d_nonzero)
    chi2_diff_nz = sum((x - tot_nz / 28.0) ** 2 / (tot_nz / 28.0) for x in d_nonzero)

    # Check single-rune words
    one_rune_words = []
    pos = 0
    for s in sents:
        for w in s.split("-"):
            wi = gp.runes_to_indices(w)
            if len(wi) == 1:
                one_rune_words.append((pos, wi[0], gp.IDX_TO_LATIN[wi[0]] if hasattr(gp, "IDX_TO_LATIN") else str(wi[0])))
            pos += len(wi)

    print(f"================ TIER {t} ================")
    print(f"  runes={n}, pages={len(pages)}, sents={len(sents)}, words={len(words)}, mean_wlen={sum(wlens)/len(wlens):.3f}")
    print(f"  page_rune_counts={[len(gp.runes_to_indices(pg)) for pg in pages]}")
    print(f"  wlen_hist(1..10)={[wlen_hist[k] for k in range(1, 11)]}")
    print(f"  F(0) count={cnt[0]} ({100*cnt[0]/n:.2f}%), max_rune=({ cnt.index(max(cnt)) }, {max(cnt)}), min_rune=({ cnt.index(min(cnt)) }, {min(cnt)})")
    print(f"  doublets={len(doublets)} ({100*len(doublets)/(n-1):.3f}%), lag2_eq={lag2_eq} ({100*lag2_eq/(n-2):.2f}%), lag3_eq={lag3_eq} ({100*lag3_eq/(n-3):.2f}%)")
    print(f"  chi2 vs U(29)      = {chi2_against(cnt, u29):.2f}")
    print(f"  chi2 vs f_P + f_P  = {chi2_against(cnt, f_plus):.2f}")
    print(f"  chi2 vs f_P - f_P  = {chi2_against(cnt, f_minus):.2f}")
    print(f"  chi2(diff nonzero) = {chi2_diff_nz:.2f}")
    print(f"  top 6 lag-IoC z    = {[(round(z,2), L, r) for z, L, _, r in best_lags[:6]]}")
    print(f"  1-rune words ({len(one_rune_words)}): {[(p, r) for p, r, _ in one_rune_words]}")


def main():
    fp = english_unigram()
    for t in (1, 2, 3):
        analyze_tier(t, fp)

    # Simulate V-DELETE with (a) 2500-rune English running key vs (b) p=8..20 repeating English keyword!
    import random
    p = CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt"
    txt = p.read_text(encoding="utf-8", errors="ignore")[100000:350000]
    words = [sk.eng_to_idx(m.group().lower()) for m in re.finditer(r"[A-Za-z]+", txt)]
    words = [w for w in words if w]
    print("\n--- Simulating V-DELETE 1-gram chi2 & mean_wlen ---")
    rng = random.Random(42)
    P_words = words[:620]
    P_flat = [r for w in P_words for r in w]
    K_run = [r for w in words[1000:2200] for r in w]

    def sim_vdel(K_seq):
        A, j, cp = [], 0, None
        for x in P_flat:
            while (x + K_seq[j % len(K_seq)]) % N == cp:
                j += 1
            cp = (x + K_seq[j % len(K_seq)]) % N
            A.append(cp)
            j += 1
        keep = [rng.random() >= 0.187 for _ in A]
        C_out = [c for c, k in zip(A, keep) if k]
        # word lengths after deletion
        idx = 0
        sw = []
        for w in P_words:
            kw = [A[idx + u] for u in range(len(w)) if keep[idx + u]]
            idx += len(w)
            if kw:
                sw.append(len(kw))
        cnt = [0] * N
        for r in C_out[:1897]:
            cnt[r] += 1
        f_plus = conv29(fp, fp, +1)
        u29 = [1.0 / N] * N
        return len(C_out), sum(sw) / len(sw), chi2_against(cnt, u29), chi2_against(cnt, f_plus)

    print("  V-DELETE + English running key :", sim_vdel(K_run))
    for kw_str in ("marigold", "circumference", "enlightenment", "theprimesaresacred"):
        kw = gp.keyword_to_indices(kw_str.upper())
        print(f"  V-DELETE + keyword({kw_str:18s}, p={len(kw):2d}):", sim_vdel(kw))


if __name__ == "__main__":
    main()
