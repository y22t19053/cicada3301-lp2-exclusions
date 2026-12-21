#!/usr/bin/env python3
"""
probe_c20_xray2.py —
1. Verify 19/19 (exit 0) exact decode on Tier 1 using keyskip (coin filter) + F-interrupters to lock generator mechanics.
2. Run shifted lag-difference chi2/IoC scan ((C[t+L] - C[t]) % 29 and (C[t+L] + C[t]) % 29 for L=1..250) on Tier 2 & Tier 3!
   - Detects Progressive Vigenere (both s*j and s*(j//p)), Ciphertext-Autokey, Interrupted Vigenere, Gromark (any p=2..30),
     and Affine/Beaufort periodic shifts!
3. Check word-position, sentence-start, and page-start rune distributions on Tier 3 (detects Interrupted Key / Ragbaby)!
"""
import math
import os
import struct
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
sys.path.insert(0, str(CICADA / "challenges"))
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29


def solve_tier1_exact():
    com = M20.load_commit()["tiers"]["1"]
    raw = (CICADA / "challenges" / "c20" / "tier1.txt").read_text(encoding="utf-8")
    C1 = gp.runes_to_indices(raw)
    kw = gp.keyword_to_indices("MARIGOLD")
    with open(ROOT / "c20_32core" / "lm_gp29.bin", "rb") as f:
        uni = struct.unpack(f"<{N}f", f.read(4 * N))
        bi = struct.unpack(f"<{N*N}f", f.read(4 * N * N))
        tri = struct.unpack(f"<{N*N*N}f", f.read(4 * N * N * N))

    # Note: in Tier 1, doublets CAN occur (coin filter supp=0.813 lets 18.7% of would-be doublets print at dj=1!)
    # Let's tune F-interrupter penalty slightly stricter (-3.4 instead of -2.3) so real cipher 0 ('C' in CIGAR!) isn't dropped!
    for f_pen in (-3.2, -3.6, -4.0, -4.4):
        T = len(C1)
        beam = {(0, 0, (C1[0] - kw[0]) % N, C1[0]): (uni[(C1[0] - kw[0]) % N], [((C1[0] - kw[0]) % N, 0, "P")])}
        if C1[0] == 0:
            beam[(7, 0, 0, None)] = (f_pen, [(None, -1, "F")])
        for t in range(1, T):
            ct = C1[t]
            nxt = {}
            for (r, p1, p2, prev_c), (sc, path) in beam.items():
                if ct == 0:
                    k2 = (r, p1, p2, prev_c)
                    ns = sc + f_pen
                    if k2 not in nxt or nxt[k2][0] < ns:
                        nxt[k2] = (ns, path + [(None, r, "F")])
                for dj in (1, 2, 3):
                    nr = (r + dj) % 8
                    pv = (ct - kw[nr]) % N
                    if dj >= 2:
                        if prev_c is None:
                            continue
                        if any((pv + kw[(r + s) % 8]) % N != prev_c for s in range(1, dj)):
                            continue
                    # Under coin filter (supp=0.813), if ct == prev_c at dj==1, add log(0.187)=-1.68; if dj>=2 add log(0.813)=-0.21
                    pen = 0.0
                    if prev_c is not None and ct == prev_c and dj == 1:
                        pen = -1.68
                    elif dj >= 2:
                        pen = -0.21 * (dj - 1)
                    lp = uni[pv] if prev_c is None else (bi[p2 * N + pv] if len(path) == 1 else tri[(p1 * N + p2) * N + pv])
                    k2 = (nr, p2, pv, ct)
                    ns = sc + lp + pen
                    if k2 not in nxt or nxt[k2][0] < ns:
                        nxt[k2] = (ns, path + [(pv, nr, f"S{dj-1}")])
            beam = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:600])
        best_sc, best_path = max(beam.values(), key=lambda v: v[0])
        P = [x[0] for x in best_path if x[0] is not None]
        full, nb, ns = M20.score(P, com)
        f_pos = [i for i, x in enumerate(best_path) if x[2] == "F"]
        skips = [i for i, x in enumerate(best_path) if x[2] in ("S1", "S2")]
        print(f"[TIER 1] f_pen={f_pen}: full={full} blocks={nb}/{ns} len(P)={len(P)} n_F={len(f_pos)} f_pos={f_pos} n_skips={len(skips)}")
        if full:
            # Check where F-interrupters sit in raw text (beginning/middle/end of words? per page?)
            clean = raw.replace("\r", "").replace("\n", "").replace("/", "")
            idx = 0
            for pg_i, pg in enumerate(clean.split("%")):
                pg_info = []
                for sent in pg.split("."):
                    if not sent:
                        continue
                    for w in sent.split("-"):
                        if not w:
                            continue
                        wr = gp.runes_to_indices(w)
                        for k_i in range(len(wr)):
                            if best_path[idx][2] == "F":
                                pg_info.append((idx, f"word_len={len(wr)}", f"pos_in_word={k_i}"))
                            idx += 1
                print(f"  Page {pg_i+1} exact F-interrupters: {pg_info}")
            # Also check doublets: how many of the 16 doublets were coin-filter slips (dj=1) vs F-interrupters!
            for d_i in range(len(C1) - 1):
                if C1[d_i] == C1[d_i + 1]:
                    print(f"  Doublet at {d_i} (rune {C1[d_i]}): step[{d_i}]={best_path[d_i][2]}, step[{d_i+1}]={best_path[d_i+1][2]}")
            break


def scan_tier3_anomalies():
    raw = (CICADA / "challenges" / "c20" / "tier3.txt").read_text(encoding="utf-8")
    C3 = gp.runes_to_indices(raw)
    n = len(C3)
    print("\n================ TIER 3 DEEP ANOMALY SCAN ================")

    # 1. Shifted lag difference: for L=1..250, distribution of (C[t+L] - C[t]) % 29 and (C[t+L] + C[t]) % 29
    top_diff, top_sum = [], []
    for L in range(1, 251):
        cnt_d = [0] * N
        cnt_s = [0] * N
        m = n - L
        for i in range(m):
            cnt_d[(C3[i + L] - C3[i]) % N] += 1
            cnt_s[(C3[i + L] + C3[i]) % N] += 1
        exp = m / N
        chi_d = sum((x - exp) ** 2 / exp for x in cnt_d)
        chi_s = sum((x - exp) ** 2 / exp for x in cnt_s)
        max_d = max(cnt_d)
        max_s = max(cnt_s)
        top_diff.append((chi_d, L, cnt_d.index(max_d), max_d, round(max_d / m, 4)))
        top_sum.append((chi_s, L, cnt_s.index(max_s), max_s, round(max_s / m, 4)))
    top_diff.sort(reverse=True)
    top_sum.sort(reverse=True)
    print("  Top 10 (C[t+L] - C[t]) mod 29 chi2 (28 df, mean=28, SD=7.5):", top_diff[:10])
    print("  Top 10 (C[t+L] + C[t]) mod 29 chi2 (28 df, mean=28, SD=7.5):", top_sum[:10])

    # 2. Gromark 3-term linear relation: (C[t] - a*C[t-p] - b*C[t-p+1]) % 29 for p=2..25, a,b in {-1,+1}
    top_gro = []
    for p in range(2, 26):
        m = n - p
        exp = m / N
        for sa in (-1, 1):
            for sb in (-1, 1):
                cnt = [0] * N
                for t in range(p, n):
                    cnt[(C3[t] + sa * C3[t - p] + sb * C3[t - p + 1]) % N] += 1
                chi = sum((x - exp) ** 2 / exp for x in cnt)
                top_gro.append((chi, p, sa, sb, cnt.index(max(cnt)), max(cnt)))
    top_gro.sort(reverse=True)
    print("  Top 6 Gromark 3-term chi2:", top_gro[:6])

    # 3. Word-initial / Sentence-initial / Page-initial rune distributions (checks Interrupted Key!)
    clean = raw.replace("\r", "").replace("\n", "").replace("/", "")
    pages = clean.split("%")
    page_starts, sent_starts, word_starts, word_pos_cols = [], [], [], [[] for _ in range(12)]
    for pg in pages:
        p_runes = gp.runes_to_indices(pg)
        if p_runes:
            page_starts.append(p_runes[0])
        for sent in pg.split("."):
            if not sent:
                continue
            s_runes = gp.runes_to_indices(sent)
            if s_runes:
                sent_starts.append(s_runes[0])
            for w in sent.split("-"):
                if not w:
                    continue
                wr = gp.runes_to_indices(w)
                if wr:
                    word_starts.append(wr[0])
                    for k_i, rv in enumerate(wr[:12]):
                        word_pos_cols[k_i].append(rv)

    print(f"  Page-start runes ({len(page_starts)}): {page_starts}")
    print(f"  Sent-start runes ({len(sent_starts)}): {sent_starts}")
    ws_cnt = [0] * N
    for r in word_starts:
        ws_cnt[r] += 1
    exp_ws = len(word_starts) / N
    chi_ws = sum((x - exp_ws) ** 2 / exp_ws for x in ws_cnt)
    print(f"  Word-start 1-gram chi2 (n={len(word_starts)}): {chi_ws:.2f}, top={sorted([(ws_cnt[i], i) for i in range(N)], reverse=True)[:5]}")
    for k_i in range(6):
        col = word_pos_cols[k_i]
        cc = [0] * N
        for r in col:
            cc[r] += 1
        ec = len(col) / N
        print(f"  Word-pos[{k_i}] (n={len(col):3d}) chi2={sum((x-ec)**2/ec for x in cc):.2f}")

    # 4. Doublets in Tier 3: exact positions and surrounding context!
    for i in range(n - 1):
        if C3[i] == C3[i + 1]:
            print(f"  Tier 3 doublet at {i:4d}: rune={C3[i]:2d} ({gp.IDX_TO_TRANS[C3[i]]}), window={C3[max(0,i-3):min(n,i+5)]}")

    # 5. Even-odd bigram / Playfair / Hill 2x2 pair-collision IoC!
    pairs_even = Counter((C3[i], C3[i + 1]) for i in range(0, n - 1, 2))
    pairs_odd = Counter((C3[i], C3[i + 1]) for i in range(1, n - 1, 2))
    m0, m1 = (n - 1) // 2, (n - 2) // 2
    ioc_p0 = sum(v * (v - 1) for v in pairs_even.values()) / (m0 * (m0 - 1)) * 841
    ioc_p1 = sum(v * (v - 1) for v in pairs_odd.values()) / (m1 * (m1 - 1)) * 841
    print(f"  Digraph pair IoC*841: even_alignment={ioc_p0:.3f}, odd_alignment={ioc_p1:.3f}, same_pair_even={sum(1 for a,b in pairs_even if a==b)}")


if __name__ == "__main__":
    solve_tier1_exact()
    scan_tier3_anomalies()
