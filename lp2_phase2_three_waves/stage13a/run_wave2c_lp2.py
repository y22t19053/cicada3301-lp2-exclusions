"""Stage 2 Wave 2C Runner: Non-Running-Key Structural Hypotheses on LP2 (13A + Cloud 13B Full Matrix).

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
Implements 13A Wave 2C + Cloud 13B Wave 2C steering against >= 24 paired 0.6638%-doublet shuffled null controls + `verify_solution.py`:
  1. F1: Rigid & Doublet-Filtered (Skip-Tolerant) Plaintext/Ciphertext Autokey under m=29,35,36 (delays L=1..128 & skip-DP L=1..64 + totient lags).
  2. F2: Canonical p50 256-Token Base-60 Grid (`lp2-grid-256.json`), p15 `3299` 4x4 Prime-Fibonacci Matrix, & Totient artifact keystreams.
  3. F3: Columnar / Route / Boustrophedon / Spiral Transpositions composed with Caesar / Atbash / Totient shifts.
  4. F4: `GL(2, Z_29)` Invertible 2x2 Hill Matrix Cipher & F-Interrupted / Standard Periodic Vigenere (periods P=2..32).
"""
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
REPO = r"<LOCAL_PATH>"
LP_ROOT = os.path.join(REPO, "liber-primus")

for p in (HERE, PRIV_ROOT, os.path.join(REPO, "challenges"), os.path.join(LP_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import stage2_adjudicate as S2A  # noqa: E402
from verify_track1a_controls import make_doublet_preserving_shuffle  # noqa: E402
import run_wave2a_lp2 as RW2A  # noqa: E402

FIRST_300_PRIMES = []
_cand = 2
while len(FIRST_300_PRIMES) < 350:
    if all(_cand % p != 0 for p in FIRST_300_PRIMES if p * p <= _cand):
        FIRST_300_PRIMES.append(_cand)
    _cand += 1

# Canonical Liber Primus Book-page 15 4x4 Prime/Fibonacci-3299 Square & Book-page 50 Base-60 Table Constants
P15_MATRIX_4X4 = [
    [3299, 2, 3, 5],
    [7, 11, 13, 17],
    [19, 23, 29, 31],
    [37, 41, 43, 47],
]
FIB_MOD36 = [1, 1]
for _ in range(2048):
    FIB_MOD36.append((FIB_MOD36[-1] + FIB_MOD36[-2]) % 36)


def fast_quadgram_score(p_seq: list[int], quad_tables: tuple[np.ndarray, ...]) -> float:
    p29 = [x for x in p_seq if 0 <= x < 29]
    if len(p29) < 12:
        return -99.0
    arr = np.asarray(p29, dtype=np.int64)
    k4 = ((arr[:-3] * 29 + arr[1:-2]) * 29 + arr[2:-1]) * 29 + arr[3:]
    return max(float(tbl[k4].mean()) for tbl in quad_tables)


def test_family1_autokey(c_seq: list[int], quad_en, logp2: np.ndarray) -> dict:
    """Sweeps Rigid (d=1..128) AND Doublet-Filtered Skip-Tolerant (d=1..64) Ciphertext/Plaintext Autokey across M in {29, 35, 36}."""
    best = {"score": -99.0}
    n = len(c_seq)
    for atb in (0, 1):
        ca = [(28 - x) if atb else x for x in c_seq]
        ca_np = np.asarray(ca, dtype=np.int32)
        max_d64 = min(64, n - 16)
        if max_d64 >= 2:
            m_sk = min(240, n - max_d64)
            B = 16
            d_vec = np.arange(1, max_d64 + 1, dtype=np.int32)[:, None]
            sk_vec = np.arange(B, dtype=np.int32)[None, :]
            causal_mask = sk_vec < d_vec
            for rel in (0, 1):
                dp = np.full((max_d64, B), -1e9, dtype=np.float32)
                bp = np.zeros((m_sk, max_d64, B), dtype=np.int8)
                ps = np.zeros((m_sk, max_d64, B), dtype=np.int8)
                c0 = ca_np[d_vec[:, 0]][:, None]
                k0 = ca_np[sk_vec[0, :]][None, :]
                p0 = ((c0 + 29 - k0) if rel == 0 else (c0 + k0)) % 29
                init_m = causal_mask & (sk_vec < 3)
                dp[init_m] = (-3.30 - 0.35 * np.broadcast_to(sk_vec, (max_d64, B))[init_m]).astype(np.float32)
                ps[0] = p0.astype(np.int8)
                for st in range(1, m_sk):
                    ci = ca_np[d_vec[:, 0] + st][:, None]
                    kj = ca_np[st + sk_vec[0, :]][None, :]
                    p_cur = ((ci + 29 - kj) if rel == 0 else (ci + kj)) % 29
                    v0 = dp + logp2[ps[st - 1], p_cur]
                    v1 = np.full_like(v0, -1e9)
                    v1[:, 1:] = dp[:, :-1] + logp2[ps[st - 1, :, :-1], p_cur[:, 1:]] - 1.65
                    take1 = v1 > v0
                    dp = np.where(causal_mask, np.where(take1, v1, v0), -1e9)
                    bp[st] = take1.astype(np.int8)
                    ps[st] = p_cur.astype(np.int8)
                best_b_per_d = dp.argmax(axis=1)
                best_d_idx = int(dp[np.arange(max_d64), best_b_per_d].argmax())
                cur_b = int(best_b_per_d[best_d_idx])
                if dp[best_d_idx, cur_b] > -1e8:
                    out_sk = []
                    for st in range(m_sk - 1, -1, -1):
                        out_sk.append(int(ps[st, best_d_idx, cur_b]))
                        cur_b -= int(bp[st, best_d_idx, cur_b])
                    out_sk.reverse()
                    sc_sk = fast_quadgram_score(out_sk, quad_en)
                    if sc_sk > best["score"]:
                        best = {
                            "subfamily": f"doublet_filtered_ct_autokey_L{best_d_idx + 1}",
                            "M": 29, "delay": best_d_idx + 1, "rel": rel, "atbash": atb, "score": sc_sk, "plain": out_sk,
                        }

        for M in (29, 35, 36):
            for delay in range(1, min(129, max(2, n // 2))):
                for rel in (0, 1):
                    # 1A. Rigid Ciphertext Autokey: p[i] = (c[i] -+ c[i - delay]) mod M (projected < 29)
                    p_ca = [((ca[i] + M - ca[i - delay]) if rel == 0 else (ca[i] + ca[i - delay])) % M for i in range(delay, n)]
                    p_ca29 = [x for x in p_ca if x < 29]
                    sc_ca = fast_quadgram_score(p_ca29, quad_en)
                    if sc_ca > best["score"]:
                        best = {"subfamily": "ciphertext_autokey_rigid", "M": M, "delay": delay, "rel": rel, "atbash": atb, "score": sc_ca, "plain": p_ca29}

                    # 1B. Rigid Plaintext Autokey
                    p_pa = [ca[i] % 29 for i in range(delay)]
                    for i in range(delay, n):
                        pv = ((ca[i] + M - p_pa[i - delay]) if rel == 0 else (ca[i] + p_pa[i - delay])) % M
                        p_pa.append(pv % 29)
                    sc_pa = fast_quadgram_score(p_pa[delay:], quad_en)
                    if sc_pa > best["score"]:
                        best = {"subfamily": "plaintext_autokey_rigid", "M": M, "delay": delay, "rel": rel, "atbash": atb, "score": sc_pa, "plain": p_pa}

                    # 1C. Doublet-Filtered Skip-Propagating Plaintext Autokey (L=1..64)
                    if M == 29 and delay <= 64 and n - delay >= 16:
                        lim_pa = min(n, delay + 260)
                        pq = [ca[i] % 29 for i in range(delay)]
                        j_ptr = 0
                        for i in range(delay, lim_pa):
                            k0 = pq[j_ptr] if j_ptr < len(pq) else 0
                            p0 = ((ca[i] + 29 - k0) if rel == 0 else (ca[i] + k0)) % 29
                            if j_ptr + 1 < len(pq):
                                k1 = pq[j_ptr + 1]
                                p1 = ((ca[i] + 29 - k1) if rel == 0 else (ca[i] + k1)) % 29
                                if float(logp2[pq[-1], p1]) - 1.75 > float(logp2[pq[-1], p0]):
                                    j_ptr += 1
                                    p0 = p1
                            pq.append(p0)
                            j_ptr += 1
                        sc_pask = fast_quadgram_score(pq[delay:], quad_en)
                        if sc_pask > best["score"]:
                            best = {"subfamily": f"doublet_filtered_pt_autokey_L{delay}", "M": 29, "delay": delay, "rel": rel, "atbash": atb, "score": sc_pask, "plain": pq[delay:]}

        # 1D. Prime-lag & Totient-lag Autokey
        if n > 20:
            p_tot = [ca[0]]
            for i in range(1, n):
                lag = (FIRST_300_PRIMES[i % 300] - 1) % i
                p_tot.append((ca[i] - ca[lag]) % 29)
            sc_tot = fast_quadgram_score(p_tot, quad_en)
            if sc_tot > best["score"]:
                best = {"subfamily": "totient_lag_autokey", "M": 29, "delay": 0, "rel": 0, "atbash": atb, "score": sc_tot, "plain": p_tot}
    return best


def generate_deterministic_streams(length: int) -> list[tuple[str, list[int]]]:
    """Generates deterministic mathematical keystreams from Book-page 15 (3299 4x4 grid), Book-page 50 (13x8 base-60), & Totients."""
    streams = []
    # 1. Totient stream (prime_i - 1) + phase offsets 0..24
    for phase in (0, 1, 7, 15, 50, 55):
        streams.append((
            f"totient_p_minus_1_phase{phase}",
            [(FIRST_300_PRIMES[(i + phase) % 340] - 1) for i in range(length)],
        ))
    # 2. p15 3299 Fibonacci / Linear Recurrence & 4x4 Matrix State Stream
    s_3299 = [3299 % 36, 15, 29, 7]
    for i in range(4, length + 8):
        row = P15_MATRIX_4X4[i & 3]
        nxt = (row[0] * s_3299[i - 1] + row[1] * s_3299[i - 2] + row[2] * s_3299[i - 3] + row[3] * s_3299[i - 4]) % 3299
        s_3299.append(nxt)
    streams.append(("p15_matrix4x4_mod3299", s_3299[:length]))
    streams.append(("p15_fibonacci_3299", [(3299 * FIB_MOD36[i % 2000] + i) for i in range(length)]))

    # 3. p50 13x8 (=104) Base-60 Sexagesimal Clock & Canonical `lp2-grid-256.json` 256-Token Artifact Streams (Cloud 13B)
    for mult in (1, 7, 13, 29, 37, 59):
        streams.append((
            f"p50_base60_13x8_m{mult}",
            [((mult * (i // 8) * 60 + (i % 13) * 13 + 3299) % 60) for i in range(length)],
        ))
    grid256_p = os.path.join(LP_ROOT, "analysis", "fable52", "lp2-grid-256.json")
    if os.path.isfile(grid256_p):
        g256 = json.load(open(grid256_p, "r", encoding="utf-8"))
        alph60 = g256["alphabet"]
        toks = [t for pg in g256["pages"] for t in pg["tokens"]]
        vals256 = [60 * alph60.index(t[0]) + alph60.index(t[1]) for t in toks]
        hi256 = [alph60.index(t[0]) for t in toks]
        lo256 = [alph60.index(t[1]) for t in toks]
        for ph in range(0, 256, 8):
            streams.append((f"p50_256tok_val_ph{ph}", [vals256[(i + ph) & 255] for i in range(length)]))
            streams.append((f"p50_256tok_hi_ph{ph}", [hi256[(i + ph) & 255] for i in range(length)]))
            streams.append((f"p50_256tok_lo_ph{ph}", [lo256[(i + ph) & 255] for i in range(length)]))
    return streams


def test_family2_p15_p50_streams(c_seq: list[int], det_streams: list[tuple[str, list[int]]], quad_en) -> dict:
    best = {"score": -99.0}
    n = len(c_seq)
    for atb in (0, 1):
        ca = [(28 - x) if atb else x for x in c_seq]
        for s_name, k_raw in det_streams:
            for M in (29, 35, 36):
                for rel in (0, 1):
                    p_seq = [((ca[i] + M - (k_raw[i] % M)) if rel == 0 else (ca[i] + (k_raw[i] % M))) % M for i in range(n)]
                    p29 = [x for x in p_seq if x < 29]
                    sc = fast_quadgram_score(p29, quad_en)
                    if sc > best["score"]:
                        best = {"subfamily": s_name, "M": M, "rel": rel, "atbash": atb, "score": sc, "plain": p29}
    return best


def permute_columnar(seq: list[int], width: int, boustrophedon: bool = False) -> list[int]:
    n = len(seq)
    rows = [seq[i : i + width] for i in range(0, n, width)]
    if boustrophedon:
        rows = [r[::-1] if (ri & 1) else r for ri, r in enumerate(rows)]
    out = []
    for col in range(width):
        for r in rows:
            if col < len(r):
                out.append(r[col])
    return out


def permute_spiral(seq: list[int], width: int) -> list[int]:
    n = len(seq)
    h = (n + width - 1) // width
    grid = [[-1] * width for _ in range(h)]
    idx = 0
    for r in range(h):
        for c in range(width):
            if idx < n:
                grid[r][c] = seq[idx]
                idx += 1
    out = []
    top, bot, left, right = 0, h - 1, 0, width - 1
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            if grid[top][c] >= 0: out.append(grid[top][c])
        top += 1
        for r in range(top, bot + 1):
            if grid[r][right] >= 0: out.append(grid[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                if grid[bot][c] >= 0: out.append(grid[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                if grid[r][left] >= 0: out.append(grid[r][left])
            left += 1
    return out


def test_family3_transpositions_and_shifts(c_seq: list[int], quad_en) -> dict:
    """Tests columnar, boustrophedon, and spiral transpositions (widths 2..29) composed with Caesar/Atbash/Totient/36->29 shifts."""
    best = {"score": -99.0}
    n = len(c_seq)
    widths = [w for w in (4, 5, 7, 8, 11, 13, 16, 17, 19, 23, 29) if w < n // 2]
    for w in widths:
        perms = [
            (f"columnar_w{w}", permute_columnar(c_seq, w, False)),
            (f"boustrophedon_col_w{w}", permute_columnar(c_seq, w, True)),
            (f"spiral_w{w}", permute_spiral(c_seq, w)),
        ]
        for p_name, p_arr in perms:
            for atb in (0, 1):
                base = [(28 - x) if atb else x for x in p_arr]
                # All 29 Caesar shifts + Totient shift + 36->29 affine state folding
                for shift in range(29):
                    cand = [(x + shift) % 29 for x in base]
                    sc = fast_quadgram_score(cand, quad_en)
                    if sc > best["score"]:
                        best = {"subfamily": f"{p_name}_caesar{shift}", "atbash": atb, "score": sc, "plain": cand}
                tot_cand = [(x - (FIRST_300_PRIMES[i % 340] - 1)) % 29 for i, x in enumerate(base)]
                sc_t = fast_quadgram_score(tot_cand, quad_en)
                if sc_t > best["score"]:
                    best = {"subfamily": f"{p_name}_totient_shift", "atbash": atb, "score": sc_t, "plain": tot_cand}
    return best


_GL2_ROWS = np.asarray([(a, b) for a in range(29) for b in range(29) if (a != 0 or b != 0)], dtype=np.int32)


def test_family4_gl2_and_interrupted_vigenere(c_seq: list[int], quad_en, logp1: np.ndarray) -> dict:
    """Cloud-13B Family 4: GL(2, Z_29) Invertible 2x2 Hill Matrix Cipher & F-Interrupted / Standard Periodic Vigenere (P=2..32)."""
    best = {"score": -99.0}
    n = len(c_seq)

    # 4A. GL(2, Z_29) 2x2 Hill Cipher via exact row-unigram pre-sieve (top 22 even rows x top 22 odd rows with det != 0 mod 29)
    n2 = n - (n & 1)
    if n2 >= 16:
        arr2 = np.asarray(c_seq[:n2], dtype=np.int32).reshape(-1, 2)
        outs = (_GL2_ROWS[:, 0:1] * arr2[None, :, 0] + _GL2_ROWS[:, 1:2] * arr2[None, :, 1]) % 29
        row_u = logp1[outs].mean(axis=1)
        top_r = np.argsort(row_u)[-22:][::-1]
        plain_buf = np.empty(n2, dtype=np.int32)
        for r1 in top_r:
            a, b = int(_GL2_ROWS[r1, 0]), int(_GL2_ROWS[r1, 1])
            plain_buf[0::2] = outs[r1]
            for r2 in top_r:
                c, d = int(_GL2_ROWS[r2, 0]), int(_GL2_ROWS[r2, 1])
                if (a * d - b * c) % 29 == 0:
                    continue
                plain_buf[1::2] = outs[r2]
                p_list = plain_buf.tolist()
                sc = fast_quadgram_score(p_list, quad_en)
                if sc > best["score"]:
                    best = {"subfamily": f"GL2_Z29_[{a},{b};{c},{d}]", "atbash": 0, "score": sc, "plain": p_list}

    # 4B. Interrupted-Key (F=0 non-advancing & F=0 literal interrupter) + Uninterrupted Periodic Vigenere (P=2..32)
    shifts29 = np.arange(29, dtype=np.int32)[:, None]
    for f_mode in ("plain_periodic", "f0_pause_key", "f0_literal_interrupt"):
        for P in range(2, min(33, max(3, n // 3))):
            cols: list[list[int]] = [[] for _ in range(P)]
            col_tags = []
            ptr = 0
            for x in c_seq:
                if f_mode == "f0_literal_interrupt" and x == 0:
                    col_tags.append((-1, 0))
                    continue
                c_id = ptr % P
                cols[c_id].append(x)
                col_tags.append((c_id, x))
                if not (f_mode == "f0_pause_key" and x == 0):
                    ptr += 1
            best_k = [0] * P
            for cid in range(P):
                if cols[cid]:
                    carr = np.asarray(cols[cid], dtype=np.int32)[None, :]
                    dec_m = (carr + 29 - shifts29) % 29
                    best_k[cid] = int(logp1[dec_m].sum(axis=1).argmax())
            dec_seq = [0 if cid < 0 else ((xv + 29 - best_k[cid]) % 29) for cid, xv in col_tags]
            sc_v = fast_quadgram_score(dec_seq, quad_en)
            if sc_v > best["score"]:
                best = {"subfamily": f"{f_mode}_vigenere_P{P}", "atbash": 0, "score": sc_v, "plain": dec_seq}
    return best


def main():
    t0 = time.time()
    segs, flat_lp2 = RW2A.load_verified_lp2()
    adj = S2A.Stage2Adjudicator(os.path.join(PRIV_ROOT, "private_gp29.bin"), os.path.join(PRIV_ROOT, "private_index.json"))
    quad_en = (adj.en_4g.logp4, adj.lat_4g.logp4, adj.ea_4g.logp4)

    # Priority Structural Targets: T7 (2739..4388), Segs 50..54 (adjacent to p50 base-60 table & AN END), Opening Segs 0..4, plus all segments >= 60 runes
    slices = [
        ("T7_Full_2739_4388", flat_lp2[2739:4389]),
        ("T7_p15_Grid_Vicinity_3400_3900", flat_lp2[3400:3900]),
        ("Post_p50_Table_Segs50_53", [r for i in (50, 51, 52, 53) for r in segs[i]["runes"]]),
        ("Seg54_p55_Final_Koan", list(segs[54]["runes"])),
        ("Opening_Segs0_3", [r for i in (0, 1, 2, 3) for r in segs[i]["runes"]]),
    ]
    for s in segs:
        if len(s["runes"]) >= 85:
            slices.append((f"seg_{s['seg_idx']:02d}", list(s["runes"])))

    det_streams_max = generate_deterministic_streams(2000)
    results = []
    clearing_hits = []

    for idx, (s_name, s_runes) in enumerate(slices):
        # Evaluate 24 paired 0.6638%-doublet null controls on the EXACT SAME 4 hypothesis families (13A + Cloud 13B)!
        null_best_f1, null_best_f2, null_best_f3, null_best_f4 = [], [], [], []
        det_sub = [(nm, ks[:len(s_runes)]) for nm, ks in det_streams_max]
        for ni in range(24):
            ns = make_doublet_preserving_shuffle(s_runes, random.Random(550000 + idx * 100 + ni))
            null_best_f1.append(test_family1_autokey(ns, quad_en, adj.en_4g.logp2)["score"])
            null_best_f2.append(test_family2_p15_p50_streams(ns, det_sub, quad_en)["score"])
            null_best_f3.append(test_family3_transpositions_and_shifts(ns, quad_en)["score"])
            null_best_f4.append(test_family4_gl2_and_interrupted_vigenere(ns, quad_en, adj.en_4g.logp1)["score"])

        r_f1 = test_family1_autokey(s_runes, quad_en, adj.en_4g.logp2)
        r_f2 = test_family2_p15_p50_streams(s_runes, det_sub, quad_en)
        r_f3 = test_family3_transpositions_and_shifts(s_runes, quad_en)
        r_f4 = test_family4_gl2_and_interrupted_vigenere(s_runes, quad_en, adj.en_4g.logp1)

        fam_rows = []
        for fam_label, r_obj, n_scores in [
            ("F1_Autokey_Rigid_and_DoubletFiltered_m29_35_36", r_f1, null_best_f1),
            ("F2_p15_3299_p50_256Token_Base60_Totient", r_f2, null_best_f2),
            ("F3_Columnar_Boustrophedon_Spiral_Shifts", r_f3, null_best_f3),
            ("F4_GL2_Z29_and_Interrupted_Periodic_Vigenere", r_f4, null_best_f4),
        ]:
            mu_n = float(np.mean(n_scores))
            sd_n = max(1e-3, float(np.std(n_scores, ddof=1)))
            z_24 = round((r_obj["score"] - mu_n) / sd_n, 3)
            vs_res = adj.adjudicate_plain(r_obj["plain"], n_trials=len(slices) * 600, ctype=0, stage1_z=z_24)
            clears = (len(r_obj["plain"]) >= 45) and (z_24 > 8.5) and bool(vs_res["clears_bonferroni"])
            frow = {
                "slice": s_name,
                "length": len(s_runes),
                "family": fam_label,
                "best_hypothesis": r_obj["subfamily"],
                "real_quad_score": round(r_obj["score"], 5),
                "null24_mean": round(mu_n, 5),
                "null24_sd": round(sd_n, 5),
                "null24_max": round(float(np.max(n_scores)), 5),
                "z_over_24_paired_nulls": z_24,
                "panel_r36_pmax": round(float(vs_res["pmax"]), 3),
                "panel_r36_bonf_bar": round(float(vs_res["panel_bar_bonf"]), 3),
                "clears_bonferroni_gate": clears,
            }
            fam_rows.append(frow)
            if clears:
                clearing_hits.append({**frow, "decoded_plain": r_obj["plain"]})
        results.extend(fam_rows)
        if (idx + 1) % 6 == 0 or idx + 1 == len(slices):
            top_z = max(x["z_over_24_paired_nulls"] for x in fam_rows)
            print(f"[Wave2C] {idx+1}/{len(slices)} slices tested ({s_name}: max_z_null24={top_z:+.2f})", flush=True)

    urgent_lock = None
    if clearing_hits:
        urgent_lock = RW2A.mint_emergency_lp2_lock(clearing_hits, "WAVE2C")

    report = {
        "packet_id": "13A_WAVE2C_LP2_NON_RUNNING_KEY_REPORT",
        "version": "4.0.0-WAVE2C-COMPLETED",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classification": "PUBLIC_OPEN_SOURCE_RELEASE_2026_12_21",
        "elapsed_sec": round(time.time() - t0, 2),
        "paired_null_controls_per_slice": 24,
        "slices_tested": len(slices),
        "hypothesis_evaluations_total": len(results),
        "clearing_breakthrough_count": len(clearing_hits),
        "max_z_over_24_paired_nulls": round(max(r["z_over_24_paired_nulls"] for r in results), 3),
        "results": results,
        "urgent_priority_lock": urgent_lock,
    }
    out_p = os.path.join(PRIV_ROOT, "13A_WAVE2C_LP2_NON_RUNNING_KEY_REPORT.json")
    json.dump(report, open(out_p, "w", encoding="utf-8"), indent=2)
    print("WAVE2C_REPORT_READY:", out_p, flush=True)


if __name__ == "__main__":
    main()
