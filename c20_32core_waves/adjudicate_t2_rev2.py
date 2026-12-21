#!/usr/bin/env python3
"""
adjudicate_t2_rev2.py — Run Carcey's 4-gram C11 hidden-step beam (extended with F-interrupter branch!)
on the top Tier-2 V-DELETE candidates from wave2b_top_t2_candidates.json, and score against COMMITMENTS.json!
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
OUT = ROOT / "c20_32core"

sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402,F401
import _heavy as H           # noqa: E402
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29
DELTA = 0.187


def build_4gram_lm():
    train_dir = CICADA / "liber-primus" / "data" / "keys" / "armada19"
    train_files = (
        "aesop_fables.txt", "arabian_nights_burton_v1.txt", "arabian_nights_lane.txt",
        "aristotle_nicomachean_ethics.txt", "bacon_novum_organum.txt",
        "bhagavad_gita_arnold.txt", "bible_douay_rheims.txt",
    )
    plain = []
    for f in train_files:
        p = train_dir / f
        if p.exists():
            for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)*", p.read_text(encoding="utf-8", errors="ignore")):
                r = sk.eng_to_idx(m.group().replace("'", ""))
                if r:
                    plain.extend(r)
    x = np.array(plain, dtype=np.int64)
    A, order = N, 4

    def counts(n):
        idx = np.zeros(len(x) - n + 1, dtype=np.int64)
        for k in range(n):
            idx = idx * A + x[k:len(x) - n + 1 + k]
        return np.bincount(idx, minlength=A ** n).astype(np.float64).reshape((A ** (n - 1), A) if n > 1 else (1, A))

    u = counts(1)[0] + 1
    p = (u / u.sum())[None, :]
    for n in range(2, order + 1):
        c = counts(n)
        lower = np.repeat(p[None], A, 0).reshape(A ** (n - 1), A)
        tot = c.sum(1, keepdims=True)
        lam = tot / (tot + float(n))
        p = lam * (c / np.maximum(tot, 1)) + (1 - lam) * lower
    return np.log(p).astype(np.float32)


def decode_vdelete_4gram_f(C_seq, K_seq, LM, beam_w=480, extra=3, f_pen=-3.75):
    K = [int(k) for k in K_seq if k < N] + [0] * 16
    nK = len(K) - 16
    lhid = math.log(DELTA)
    lpri = math.log(1.0 - DELTA)
    topk_by_depth = (4, 3, 2)
    rows = {}

    def row(ctx):
        i = (ctx[0] * N + ctx[1]) * N + ctx[2]
        r = rows.get(i)
        if r is None:
            a = LM[i]
            r = rows[i] = (a.tolist(), np.argsort(-a, kind="stable").tolist())
        return r

    def hidden(j, cp, ctx, topk):
        if j >= nK:
            return []
        lp, order = row(ctx)
        out, kj = [], K[j]
        for p in order:
            c, t = (p + kj) % N, j
            if c == cp:
                t = j + 1
                while t < nK and (p + K[t]) % N == cp:
                    t += 1
                if t >= nK:
                    continue
                c = (p + K[t]) % N
            out.append((lp[p] + lhid, t + 1, c, (ctx[1], ctx[2], p), p))
            if len(out) == topk:
                break
        return out

    def printed(j, cp, ctx, ci):
        if ci == cp:
            return []
        lp = row(ctx)[0]
        out = []
        for s in range(4):
            if j + s >= nK:
                break
            p = (ci - K[j + s]) % N
            if any((p + K[j + t]) % N != cp for t in range(s)):
                continue
            out.append((lp[p] + lpri, j + s + 1, (ctx[1], ctx[2], p), p))
        return out

    beam = {(0, -1, (0, 0, 0)): (0.0, None)}
    for ci in C_seq:
        new, hmemo = {}, {}
        for (j, cp, ctx), (sc, path) in beam.items():
            if ci == 0:
                # Spliced F-interrupter branch: pauses j, cp, ctx and emits nothing
                k_f = (j, cp, ctx)
                cur_f = new.get(k_f)
                if cur_f is None or cur_f[0] < sc + f_pen:
                    new[k_f] = (sc + f_pen, path)
            frontier = {(j, cp, ctx): sc}
            for depth in range(extra + 1):
                nxt = {}
                for (j0, cp0, ctx0), s0 in frontier.items():
                    for dl, j1, ctx1, p in printed(j0, cp0, ctx0, ci):
                        key = (j1, ci, ctx1)
                        tot = s0 + dl
                        cur = new.get(key)
                        if cur is None or cur[0] < tot:
                            new[key] = (tot, (p, path))
                    if depth < extra:
                        hk = (j0, cp0, ctx0, depth)
                        hs = hmemo.get(hk)
                        if hs is None:
                            hs = hmemo[hk] = hidden(j0, cp0, ctx0, topk_by_depth[depth])
                        for dl, j1, cp1, ctx1, p in hs:
                            k2, v = (j1, cp1, ctx1), s0 + dl
                            if v > nxt.get(k2, -math.inf):
                                nxt[k2] = v
                frontier = nxt
        if not new:
            break
        beam = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:beam_w])
    if not beam:
        return -999.0, []
    best_sc, path = max(beam.values(), key=lambda v: v[0])
    out = []
    while path is not None:
        out.append(path[0])
        path = path[1]
    out.reverse()
    return best_sc / max(1, len(C_seq)), out


def main():
    cand_file = OUT / "wave2b_top_t2_candidates.json"
    if not cand_file.exists():
        print("Missing wave2b_top_t2_candidates.json")
        sys.exit(1)
    print("Training 4-gram interpolated GP LM (armada19)...", flush=True)
    LM = build_4gram_lm()

    # Quick plant control first: test on plant_tier2_vdelete.json!
    plant = json.loads((OUT / "plant_tier2_vdelete.json").read_text(encoding="utf-8"))
    w1_blob = (OUT / "running_keys_gp.bin").read_bytes()
    k_true = list(w1_blob[plant["true_key_offset"]:plant["true_key_offset"] + 3000])
    psc, pout = decode_vdelete_4gram_f(plant["printed_runes"][:180], k_true, LM, beam_w=320)
    print(f"  [PLANT-T2 4-gram rev2+F] 180-rune English score: H.english_score={H.english_score(pout):.3f}, logp={psc:.3f}", flush=True)

    cands = json.loads(cand_file.read_text(encoding="utf-8"))
    w2_blob = (OUT / "running_keys_wave2_gp.bin").read_bytes()
    w2_idx = json.loads((OUT / "running_keys_wave2_index.json").read_text(encoding="utf-8"))
    t2_com = M20.load_commit()["tiers"]["2"]
    raw2 = (CICADA / "challenges" / "c20" / "tier2.txt").read_text(encoding="utf-8")
    C2 = gp.runes_to_indices(raw2)

    def doc_for_off(off):
        for d in w2_idx:
            if d["offset"] <= off < d["offset"] + d["length"]:
                return f"{d['name']}+{off - d['offset']}"
        return f"off:{off}"

    print("\n--- Adjudicating Top 12 Wave-2 Tier 2 Forward Offsets on 180-rune Replication Window ---", flush=True)
    best_eng = -99.0
    for item in cands.get("fwd_wave2", [])[:12]:
        off = item["offset"]
        K_slice = list(w2_blob[off:off + 3200])
        lsc, dec180 = decode_vdelete_4gram_f(C2[:180], K_slice, LM, beam_w=240)
        esc = H.english_score(dec180) if len(dec180) >= 20 else -99.0
        best_eng = max(best_eng, esc)
        print(f"  {doc_for_off(off):44s} sc44={item['sc44']:.3f} -> L=180 eng_score={esc:.3f}", flush=True)
        if esc > -4.85:
            print("  [ESCALATING TO FULL 1897 RUNES!]", flush=True)
            _, full_dec = decode_vdelete_4gram_f(C2, K_slice, LM, beam_w=640)
            full, nb, ns = M20.score(full_dec, t2_com)
            print(f"    -> FULL={full} BLOCKS={nb}/{ns}", flush=True)

    print("\n--- Adjudicating Top 10 Dictionary Periodic V-DELETE Keywords on L=180 ---", flush=True)
    for item in cands.get("dict_periodic", [])[:10]:
        w_str = item["word"]
        ph = item["phase"]
        kw = gp.keyword_to_indices(w_str)
        rot = kw[ph:] + kw[:ph]
        K_rep = [rot[i % len(rot)] for i in range(3200)]
        lsc, dec180 = decode_vdelete_4gram_f(C2[:180], K_rep, LM, beam_w=240)
        esc = H.english_score(dec180) if len(dec180) >= 20 else -99.0
        best_eng = max(best_eng, esc)
        print(f"  word={w_str:20s} ph={ph:2d} sc44={item['sc44']:.3f} -> L=180 eng_score={esc:.3f}", flush=True)
        if esc > -4.85:
            _, full_dec = decode_vdelete_4gram_f(C2, K_rep, LM, beam_w=640)
            full, nb, ns = M20.score(full_dec, t2_com)
            print(f"    -> FULL={full} BLOCKS={nb}/{ns}", flush=True)

    print(f"\n4-gram rev2+F Tier-2 adjudication complete (best L=180 eng_score={best_eng:.3f}, English threshold > -4.85).", flush=True)


if __name__ == "__main__":
    main()
