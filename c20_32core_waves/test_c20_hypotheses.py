#!/usr/bin/env python3
"""
test_c20_hypotheses.py —
1. Lock 19/19 (exit 0) on Tier 1 by inspecting runes 1600..1889 of tier1.txt.
2. Measure exact 1-gram chi2 and max lag-difference chi2 (L=2..250) across 10 candidate 2013-era Cicada hand-cipher
   constructions on 1,555 runes (with coin filter supp=0.813 + 11 F-interrupters) vs Tier 3's observed (28.40, 52.20, 49.36).
"""
import random
import re
import sys
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
sys.path.insert(0, str(CICADA / "challenges"))
import _heavy as H           # noqa: E402
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29


def fix_tier1_block16():
    com = M20.load_commit()["tiers"]["1"]
    slots = set(com["block_hashes_padded"])
    raw = (CICADA / "challenges" / "c20" / "tier1.txt").read_text(encoding="utf-8")
    C1 = gp.runes_to_indices(raw)
    kw = gp.keyword_to_indices("MARIGOLD")

    # Let's check all subsets of F-positions near the 9 found [77, 84, 306, 325, 977, 1169, 1667, 1700, 1845]
    # Wait: blocks 0..15 (runes 0..1600 of P) ALL matched! So F-positions < 1606 [77, 84, 306, 325, 977, 1169] are 100% EXACT!
    # Let's check all F-positions >= 1600 in C1!
    f_tail = [i for i in range(1600, len(C1)) if C1[i] == 0]
    print("Tier 1 C1[i]==0 for i>=1600:", f_tail)
    # Run exact beam with fixed F-set on >=1600 (subsets of size 1..4 of f_tail)!
    from itertools import combinations
    fixed_early = {77, 84, 306, 325, 977, 1169}
    import struct
    with open(ROOT / "c20_32core" / "lm_gp29.bin", "rb") as f:
        uni = struct.unpack(f"<{N}f", f.read(4 * N))
        bi = struct.unpack(f"<{N*N}f", f.read(4 * N * N))
        tri = struct.unpack(f"<{N*N*N}f", f.read(4 * N * N * N))

    for r_sz in range(0, 5):
        for comb in combinations(f_tail, r_sz):
            fset = fixed_early | set(comb)
            # Decode with exact fset (no guessing F!) and coin-filter skips
            T = len(C1)
            beam = {(0, 0, (C1[0] - kw[0]) % N, C1[0]): (uni[(C1[0] - kw[0]) % N], [(C1[0] - kw[0]) % N])}
            for t in range(1, T):
                ct = C1[t]
                nxt = {}
                if t in fset:
                    for (r, p1, p2, prev_c), (sc, path) in beam.items():
                        nxt[(r, p1, p2, prev_c)] = (sc, path)
                    beam = nxt
                    continue
                for (r, p1, p2, prev_c), (sc, path) in beam.items():
                    for dj in (1, 2, 3):
                        nr = (r + dj) % 8
                        pv = (ct - kw[nr]) % N
                        if dj >= 2 and any((pv + kw[(r + s) % 8]) % N != prev_c for s in range(1, dj)):
                            continue
                        pen = -1.68 if (ct == prev_c and dj == 1) else (-0.21 * (dj - 1))
                        lp = bi[p2 * N + pv] if len(path) == 1 else tri[(p1 * N + p2) * N + pv]
                        k2 = (nr, p2, pv, ct)
                        ns = sc + lp + pen
                        if k2 not in nxt or nxt[k2][0] < ns:
                            nxt[k2] = (ns, path + [pv])
                beam = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:250])
            _, P = max(beam.values(), key=lambda v: v[0])
            full, nb, ns = M20.score(P, com)
            if nb >= 18 or full:
                print(f"  HIT! comb={comb} total_F={sorted(fset)} -> full={full} blocks={nb}/{ns} len(P)={len(P)}")
                if full:
                    return sorted(fset)
    return None


def fingerprint(C):
    n = len(C)
    cnt = [0] * N
    for x in C:
        cnt[x] += 1
    exp1 = n / N
    chi1 = sum((x - exp1) ** 2 / exp1 for x in cnt)
    max_d, max_dL, max_s, max_sL = 0.0, 0, 0.0, 0
    for L in range(2, 201):
        cd, cs = [0] * N, [0] * N
        m = n - L
        for i in range(m):
            cd[(C[i + L] - C[i]) % N] += 1
            cs[(C[i + L] + C[i]) % N] += 1
        ex = m / N
        xd = sum((x - ex) ** 2 / ex for x in cd)
        xs = sum((x - ex) ** 2 / ex for x in cs)
        if xd > max_d:
            max_d, max_dL = xd, L
        if xs > max_s:
            max_s, max_sL = xs, L
    return round(chi1, 1), (round(max_d, 1), max_dL), (round(max_s, 1), max_sL)


def enc_with_coin_and_f(P, K_fn, rng, n_f=11):
    # Coin filter supp=0.813 + splice n_f F-interrupters
    out, j, cp = [], 0, None
    for i, p in enumerate(P):
        while True:
            kj = K_fn(j, i, P, out)
            c = (p + kj) % N
            j += 1
            if c == cp and rng.random() < 0.813:
                continue
            cp = c
            out.append(c)
            break
    # Splice n_f F-interrupters
    pos = sorted(rng.sample(range(len(out)), n_f), reverse=True)
    for idx in pos:
        out.insert(idx, 0)
    return out


def sim_tier3_families():
    p = CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt"
    txt = p.read_text(encoding="utf-8", errors="ignore")[150000:300000]
    stream = [r for m in re.finditer(r"[A-Za-z]+", txt) for r in sk.eng_to_idx(m.group().lower())]
    P = stream[:1544]
    K_eng = stream[10000:15000]
    rng = random.Random(2026)

    kw1 = gp.keyword_to_indices("PILGRIM")        # p=7
    kw2 = gp.keyword_to_indices("SHADOWS")        # p=7 or 11:
    kw11 = gp.keyword_to_indices("ENLIGHTENED")   # p=11

    print("\n================ TIER 3 FAMILY FINGERPRINT COMPARISON ================")
    print("  REAL TIER 3 OBSERVED                         : chi1=28.4  max_diff=(52.2, L=249)  max_sum=(49.4, L=215)")

    kw_lab = gp.keyword_to_indices("LABYRINTH")
    cands = [
        ("1. ACA Progressive KW[j%p] + (j//p)", lambda j, i, P_, O_: (kw_lab[j % len(kw_lab)] + (j // len(kw_lab))) % N),
        ("2. Per-rune Progressive KW[j%p] + 3*j", lambda j, i, P_, O_: (kw_lab[j % len(kw_lab)] + 3 * j) % N),
        ("3. Two-Keyword KW7[j%7] + KW10[j%10] (p=70)", lambda j, i, P_, O_: (kw1[j % len(kw1)] + kw11[j % len(kw11)]) % N),
        ("4. Affine Running-Key P + 2*K_eng", lambda j, i, P_, O_: (2 * K_eng[j]) % N),
        ("5. Affine Running-Key P + 5*K_eng", lambda j, i, P_, O_: (5 * K_eng[j]) % N),
        ("6. Affine Plaintext-Autokey P_i + 2*P_{i-7}", lambda j, i, P_, O_: (kw1[j % len(kw1)] if i < 7 else (2 * P_[i - 7]) % N)),
        ("7. Affine Plaintext-Autokey P_i + 7*P_{i-10}", lambda j, i, P_, O_: (kw11[j % len(kw11)] if i < 10 else (7 * P_[i - 10]) % N)),
        ("8. Quadratic stream (3*j^2 + 7*j + 11)%29", lambda j, i, P_, O_: (3 * j * j + 7 * j + 11) % N),
    ]
    for label, fn in cands:
        C_sim = enc_with_coin_and_f(P, fn, random.Random(101), n_f=11)
        f1, fd, fs = fingerprint(C_sim)
        print(f"  {label:45s}: chi1={f1:5.1f}  max_diff={fd}  max_sum={fs}")

    # Also test Running-Sum of Keyword: K[j] = (K[j-1] + KW[j % p]) % 29
    kw9 = gp.keyword_to_indices("CHRONICLE")
    ksum = [0] * 4000
    ksum[0] = kw9[0]
    for j in range(1, 4000):
        ksum[j] = (ksum[j - 1] + kw9[j % len(kw9)]) % N
    C_sim = enc_with_coin_and_f(P, lambda j, i, P_, O_: ksum[j], random.Random(101), n_f=11)
    print(f"  {'9. Running-Sum of Keyword K[j]=K[j-1]+KW[j%9]':45s}: chi1={fingerprint(C_sim)[0]:5.1f}  max_diff={fingerprint(C_sim)[1]}  max_sum={fingerprint(C_sim)[2]}")

    # Also test Keyed-Alphabet Vigenere / Quagmire IV or Bifid!
    # Build mixed alphabet from keyword "SHADOW"
    seen = []
    for x in gp.keyword_to_indices("SHADOW") + list(range(N)):
        if x not in seen:
            seen.append(x)
    inv_seen = [0] * N
    for idx_s, val_s in enumerate(seen):
        inv_seen[val_s] = idx_s
    # Keyed-Alphabet Vigenere (Quagmire III) with p=10 keyword + progressive / or Plaintext-Autokey indexed by i (on clash +1)
    out, cp = [], None
    r2 = random.Random(102)
    for i_p, p_val in enumerate(P):
        k_val = kw11[i_p] if i_p < len(kw11) else P[i_p - len(kw11)]
        c = seen[(inv_seen[p_val] + inv_seen[k_val]) % N]
        if c == cp and r2.random() < 0.813:
            c = (c + 1) % N
        cp = c
        out.append(c)
    for idx in sorted(r2.sample(range(len(out)), 11), reverse=True):
        out.insert(idx, 0)
    print(f"  {'10. Keyed-Alphabet Plaintext-Autokey':45s}: chi1={fingerprint(out)[0]:5.1f}  max_diff={fingerprint(out)[1]}  max_sum={fingerprint(out)[2]}")


if __name__ == "__main__":
    fix_tier1_block16()
    sim_tier3_families()
