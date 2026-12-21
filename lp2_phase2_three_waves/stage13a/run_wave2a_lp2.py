"""Stage 2 Wave 2A Runner: 106-Book + 3 Non-English Survivors Space-Blind V-SILENT (m=35..36) & V-DELETE (0.187) LP2 Sweep.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
Enforces:
  - Trust Anchor verification (12,956 runes, 55 segments, SHA-256 == 023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585)
  - 12 Planted Positive Controls across English (106-book), Word-Compound Pinyin, German, and Latin under m=35, m=36, and V-DELETE
  - >= 24 Paired 0.6638%-doublet shuffled null controls + `liber-primus/verify_solution.py` 12-register Bonferroni adjudication
  - Full 55-Segment LP2 Sweep + Continuous T7 Cross-Divider Stream (pos 2739..4388 crossing p15 red $ divider at 3612 without reset!)
  - Instant RFC 3161 + OpenTimestamps Emergency Priority Lock on any clearing hit.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
try:
    import torch
except ImportError:
    torch = None

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
WORK_S2 = os.path.join(HERE, "work_s2")
os.makedirs(WORK_S2, exist_ok=True)

REPO = r"<LOCAL_PATH>"
LP_ROOT = os.path.join(REPO, "liber-primus")

for p in (HERE, PRIV_ROOT, os.path.join(REPO, "challenges"), os.path.join(LP_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import c11_alt_constructions as C11  # noqa: E402
import priority_timestamp_vault as PTV  # noqa: E402
import stage2_adjudicate as S2A  # noqa: E402
from verify_track1a_controls import key_passage_matches, make_doublet_preserving_shuffle  # noqa: E402
try:
    import wave2a_corpus_and_cuda as W2C  # noqa: E402
except ImportError:
    import wave2a_corpus_builder as W2C  # noqa: E402

EXPECT_LP2_SHA256 = "023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585"
REG_NAMES = {0: "english_spaceblind", 1: "pinyin_wordcompound", 2: "german_original", 3: "latin_classical"}


def load_verified_lp2() -> tuple[list[dict], list[int]]:
    data = json.load(open(os.path.join(PRIV_ROOT, "lp2_canonical_segments.json"), "r", encoding="utf-8"))
    segs = data["segments"]
    flat = [r for s in segs for r in s["runes"]]
    assert len(flat) == 12956, f"Expected 12956 runes, got {len(flat)}"
    sha = hashlib.sha256(",".join(map(str, flat)).encode("ascii")).hexdigest()
    assert sha == EXPECT_LP2_SHA256, f"LP2 trust anchor mismatch: {sha}"
    return segs, flat


def decode_slice_viterbi(
    cipher: list[int],
    key_slice: np.ndarray,
    ctype: int,
    M: int,
    rel: int,
    atb: int,
    A_plain: int,
    u_src: np.ndarray,
    b_src: np.ndarray,
) -> list[int]:
    """Reconstructs best plaintext rune sequence (filtering out space symbol 29) from a top CUDA hit for verify_solution.py."""
    L = min(len(cipher), 240)
    mu = ((M / 29.0) * (M / (M - 1.0))) if ctype == 4 else 1.274
    BW, pad = 72, 28
    q_drop = ((M - 29.0) / M) if ctype == 4 else 0.187
    q_keep = 1.0 - q_drop
    pens = [math.log(q_keep), math.log(q_drop * q_keep), math.log((q_drop**2) * q_keep), math.log((q_drop**3) * q_keep)]
    wf = b_src + u_src[None, None, :]

    c_arr = [(28 - x) if atb else x for x in cipher[:L]]
    kn = len(key_slice)

    def dec_sym(c_val: int, kv: int) -> int:
        if kv >= 36:
            return 31
        kv_m = kv % M
        if rel == 0: p = (c_val + M - kv_m) % M
        elif rel == 1: p = (c_val + kv_m) % M
        else: p = (kv_m + M - c_val) % M
        return p if p < A_plain else 31

    dp = np.full((L, BW), -1e9, dtype=np.float32)
    ps = np.full((L, BW), 31, dtype=np.int32)
    bp = np.full((L, BW), -1, dtype=np.int32)

    for b in range(BW):
        if pad - 1 <= b < pad + 9 and b < kn:
            p = dec_sym(c_arr[0], int(key_slice[b]))
            if p < A_plain:
                dp[0, b] = float(u_src[p])
                ps[0, b] = p

    prev_off = 0
    for i in range(1, L):
        cur_off = int(round(mu * i))
        is_dbl = (c_arr[i] == c_arr[i - 1])
        for b in range(BW):
            j = cur_off + b
            if j < 2 or j >= kn:
                continue
            p = dec_sym(c_arr[i], int(key_slice[j]))
            if p >= A_plain:
                continue
            best_v, best_p = -1e9, -1
            for d_idx, dj in enumerate((1, 2, 3, 4)):
                if d_idx == 0 and is_dbl:
                    continue
                pb = (j - dj) - prev_off
                if 0 <= pb < BW and dp[i - 1, pb] > -1e8:
                    v = float(dp[i - 1, pb]) + float(wf[d_idx, ps[i - 1, pb], p]) + pens[d_idx]
                    if v > best_v:
                        best_v, best_p = v, pb
                if d_idx == 0 and not is_dbl and j >= 2:
                    if dec_sym(c_arr[i - 1], int(key_slice[j - 1])) == p:
                        pb2 = (j - 2) - prev_off
                        if 0 <= pb2 < BW and dp[i - 1, pb2] > -1e8:
                            v2 = float(dp[i - 1, pb2]) + float(wf[0, ps[i - 1, pb2], p]) + pens[0]
                            if v2 > best_v:
                                best_v, best_p = v2, pb2
            dp[i, b] = best_v
            ps[i, b] = p
            bp[i, b] = best_p
        prev_off = cur_off

    best_b = int(dp[L - 1].argmax())
    if dp[L - 1, best_b] <= -1e8:
        return []
    out_p = []
    cur = best_b
    for i in range(L - 1, -1, -1):
        if ps[i, cur] < 29:
            out_p.append(int(ps[i, cur]))
        cur = int(bp[i, cur])
        if cur < 0 and i > 0:
            break
    out_p.reverse()
    return out_p


def run_planted_calibration(radar29: W2C.Wave2ACudaRadar, radar36: W2C.Wave2ACudaRadar, meta: dict) -> dict:
    """Runs 12 blind planted positive controls across English (106-book), Pinyin, German, Latin under m=35, m=36, V-DELETE."""
    rng = random.Random(20261217)
    cat_streams29 = {}
    for st in meta["streams29"]:
        cat_streams29.setdefault(st["category"], []).append(st)
    cat_streams36 = {}
    for st in meta["streams36"]:
        cat_streams36.setdefault(st["category"], []).append(st)

    specs = [
        ("EN_106book_VSILENT36_K36", radar36, meta["streams36"], "cicada106_en_k36", 4, 36, 0),
        ("EN_106book_VSILENT35_K36", radar36, meta["streams36"], "cicada106_en_k36", 4, 35, 0),
        ("EN_106book_VSILENT36_K29", radar29, meta["streams29"], "cicada106_en", 4, 36, 0),
        ("EN_106book_VDELETE0187",   radar29, meta["streams29"], "cicada106_en", 3, 29, 0),
        ("PINYIN_WC_VSILENT36_K36",  radar36, meta["streams36"], "pinyin_12c_k36", 4, 36, 1),
        ("PINYIN_WC_VSILENT35_K36",  radar36, meta["streams36"], "pinyin_12c_k36", 4, 35, 1),
        ("PINYIN_WC_VDELETE0187",    radar29, meta["streams29"], "pinyin_12c", 3, 29, 1),
        ("GERMAN_VSILENT36_K36",     radar36, meta["streams36"], "german_12c_k36", 4, 36, 2),
        ("GERMAN_VSILENT35_K29",     radar29, meta["streams29"], "german_12c", 4, 35, 2),
        ("GERMAN_VDELETE0187",       radar29, meta["streams29"], "german_12c", 3, 29, 2),
        ("LATIN_VSILENT36_K36",      radar36, meta["streams36"], "latin_12c_k36", 4, 36, 3),
        ("LATIN_VDELETE0187",        radar29, meta["streams29"], "latin_12c", 3, 29, 3),
    ]

    trials = []
    rank1_hits = 0
    for label, rad, st_list, cat_key, ctype, M, prof in specs:
        pool = [s for s in st_list if s["category"] == cat_key and s["length"] >= 2500]
        if len(pool) < 2:
            pool = [s for s in st_list if s["length"] >= 2500]
        p_st = rng.choice(pool)
        k_st = rng.choice([s for s in pool if s["offset"] != p_st["offset"]] or pool)

        p_off = p_st["offset"] + rng.randrange(50, p_st["length"] - 1200)
        k_off = k_st["offset"] + rng.randrange(50, k_st["length"] - 1800)
        A_p = 30 if ctype == 4 else 29
        P_raw = [int(x) for x in rad.corp_np[p_off : p_off + 420] if x < A_p][:340]
        K_raw = [int(x) % M for x in rad.corp_np[k_off : k_off + 1600] if x < rad.max_k_sym]

        if ctype == 4:
            A_full = C11._strict(P_raw, K_raw, M)
            cip = [c for c in A_full if c < 29][:220]
        else:
            P29 = [x for x in P_raw if x < 29][:300]
            K29 = [x for x in K_raw if x < 29]
            A_full = C11._strict(P29, K29, 29)
            cip = [c for c in A_full if rng.random() >= 0.187][:220]

        res6 = rad.scan_6variants(cip, ctype=ctype, M=M, profile=prof, A_plain=A_p, top_k=3)
        top_hit = res6[0]["hits"][0] if res6[0]["hits"] else {"z_full": -9.0, "key_offset": -1, "stream_id": -1}
        hit_off = top_hit["key_offset"]
        matched = (abs(hit_off - k_off) <= 96) or (hit_off >= 0 and key_passage_matches(rad.corp_np, hit_off, k_off, 80)[0])
        if matched:
            rank1_hits += 1
        trials.append({
            "label": label,
            "ctype": "V-SILENT" if ctype == 4 else "V-DELETE",
            "modulus": M,
            "register": REG_NAMES[prof],
            "planted_key_stream": k_st["name"],
            "planted_key_offset": k_off,
            "recovered_rank1_offset": hit_off,
            "rank1_z_full": top_hit["z_full"],
            "rank1_exact_recovery": matched,
        })
    return {
        "planted_positive_count": len(trials),
        "rank1_recovered_count": rank1_hits,
        "rank1_power_pct": round(100.0 * rank1_hits / max(1, len(trials)), 2),
        "trials": trials,
    }


def mint_emergency_lp2_lock(clearing_hits: list[dict], wave_tag: str) -> dict:
    salt_hex = os.urandom(32).hex()
    lock_payload = {
        "wave": wave_tag,
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "author": "Jason Yao (@y22t19053)",
        "cryptographic_salt_256bit_hex": salt_hex,
        "clearing_hits": clearing_hits,
    }
    priv_lock_p = os.path.join(PTV.VAULT_DIR, f"LOCAL_ONLY_{wave_tag}_LP2_BREAKTHROUGH_RAW.json")
    json.dump(lock_payload, open(priv_lock_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    ts_rec = PTV.mint_priority_timestamp(priv_lock_p, f"URGENT_{wave_tag}_LP2_BREAKTHROUGH")
    pub_lock = {
        "packet_id": "URGENT_LP2_C0_BREAKTHROUGH_PRIORITY_LOCK",
        "wave": wave_tag,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_clearing_segments": len(clearing_hits),
        "zero_knowledge_timestamp_receipt": ts_rec,
    }
    out_p = os.path.join(PRIV_ROOT, "URGENT_LP2_C0_BREAKTHROUGH_PRIORITY_LOCK.json")
    json.dump(pub_lock, open(out_p, "w", encoding="utf-8"), indent=2)
    return pub_lock


def main():
    t0 = time.time()
    meta = W2C.build_wave2a_corpora_and_profiles()
    segs, flat_lp2 = load_verified_lp2()

    print(
        f"[Wave2A] Loaded {meta['cicada_standard_books_loaded']} Cicada books + {meta['german_books_loaded']} German + "
        f"{meta['latin_verified_books_loaded']} Latin + {meta['pinyin_wordcompound_books_loaded']} Word-Compound Pinyin | "
        f"GP29={meta['gp29_total_runes']:,} runes, GP36={meta['gp36_total_symbols']:,} syms",
        flush=True,
    )

    radar29 = W2C.Wave2ACudaRadar(meta["gp29_bin"], meta["profiles_npz"], max_k_sym=29)
    radar36 = W2C.Wave2ACudaRadar(meta["gp36_bin"], meta["profiles_npz"], max_k_sym=36)
    adj = S2A.Stage2Adjudicator(os.path.join(PRIV_ROOT, "private_gp29.bin"), os.path.join(PRIV_ROOT, "private_index.json"))

    # 1. Blind 12-Plant Positive Power Calibration
    cal_res = run_planted_calibration(radar29, radar36, meta)
    print(f"[Wave2A] Blind Planted Calibration: {cal_res['rank1_recovered_count']}/{cal_res['planted_positive_count']} ({cal_res['rank1_power_pct']}%)", flush=True)

    # 2. Calibrate 24 Paired 0.6638%-Doublet Shuffled Null Controls across representative LP2 lengths (L=120, L=240)
    t7_stream = flat_lp2[2739:4389]  # Exact 1,650-rune T7 span (book pages 11..18 crossing p15 red $ divider at 3612!)
    null_controls_24 = []
    for ni in range(24):
        null_c = make_doublet_preserving_shuffle(t7_stream[:240], random.Random(20262400 + ni))
        r36 = radar36.scan_6variants(null_c, ctype=4, M=36, profile=ni % 4, A_plain=30, top_k=1)
        r35 = radar36.scan_6variants(null_c, ctype=4, M=35, profile=ni % 4, A_plain=30, top_k=1)
        rvd = radar29.scan_6variants(null_c, ctype=3, M=29, profile=ni % 4, A_plain=29, top_k=1)
        bz36 = max(v["hits"][0]["z_full"] for v in r36 if v["hits"])
        bz35 = max(v["hits"][0]["z_full"] for v in r35 if v["hits"])
        bzvd = max(v["hits"][0]["z_full"] for v in rvd if v["hits"])
        null_controls_24.append({"null_idx": ni, "max_z_vsilent36": bz36, "max_z_vsilent35": bz35, "max_z_vdelete": bzvd})

    null_z_all = [max(x["max_z_vsilent36"], x["max_z_vsilent35"], x["max_z_vdelete"]) for x in null_controls_24]
    null_z_mean = float(np.mean(null_z_all))
    null_z_sd = max(0.15, float(np.std(null_z_all, ddof=1)))
    null_z_max = float(np.max(null_z_all))
    bonf_z_gate = max(null_z_max + 2.5, null_z_mean + 8.5 * null_z_sd)
    print(f"[Wave2A] 24-Paired-Null Calibration: mean_max_z={null_z_mean:.3f}, sd={null_z_sd:.3f}, max={null_z_max:.3f}, bonf_gate={bonf_z_gate:.3f}", flush=True)

    # 3. Build Target List: All 55 Canonical LP2 Segments + Continuous T7 Cross-Divider Windows (2739..4388)
    targets = []
    for s in segs:
        if len(s["runes"]) >= 24:
            targets.append({"id": f"seg_{s['seg_idx']:02d}", "kind": "lp2_segment", "runes": s["runes"]})
    # Continuous T7 slices crossing segment breaks AND crossing p15 red $ divider at global index 3612 (T7 offset 873)!
    for w_off in (0, 220, 440, 660, 755, 980, 1200, 1410):
        sl = t7_stream[w_off : w_off + 240]
        if len(sl) >= 120:
            targets.append({
                "id": f"T7_continuous_{2739+w_off}_{2739+w_off+len(sl)}",
                "kind": "T7_cross_p15_divider" if (w_off <= 873 <= w_off + len(sl)) else "T7_continuous",
                "runes": sl,
            })

    # Mode Matrix: (mode_name, radar_obj, st_meta, ctype, M, A_plain, profiles_to_test)
    modes = [
        ("VSILENT_m36_K36", radar36, meta["streams36"], 4, 36, 30, (0, 1, 2, 3)),
        ("VSILENT_m35_K36", radar36, meta["streams36"], 4, 35, 30, (0, 1, 2, 3)),
        ("VSILENT_m36_K29", radar29, meta["streams29"], 4, 36, 30, (0, 1, 2, 3)),
        ("VSILENT_m35_K29", radar29, meta["streams29"], 4, 35, 30, (0, 1, 2, 3)),
        ("VDELETE_0187_K29", radar29, meta["streams29"], 3, 29, 29, (0, 1, 2, 3)),
    ]

    target_summaries = []
    clearing_hits = []
    total_anchor_evals = 0

    for ti, tgt in enumerate(targets):
        best_rec = {"z_full": -99.0}
        c_runes = tgt["runes"]
        for m_name, rad, st_meta, ctype, M, A_p, profs in modes:
            for prof in profs:
                res6 = rad.scan_6variants(c_runes, ctype=ctype, M=M, profile=prof, A_plain=A_p, top_k=2)
                total_anchor_evals += rad.n_anc * 6
                for vr in res6:
                    if not vr["hits"]:
                        continue
                    h0 = vr["hits"][0]
                    if h0["z_full"] > best_rec["z_full"]:
                        sid = h0["stream_id"]
                        st_name = st_meta[sid]["name"] if 0 <= sid < len(st_meta) else f"sid_{sid}"
                        best_rec = {
                            "mode": m_name,
                            "register": REG_NAMES[prof],
                            "profile_id": prof,
                            "ctype": ctype,
                            "M": M,
                            "A_plain": A_p,
                            "rel": vr["rel"],
                            "atbash": vr["atbash"],
                            "z_full": h0["z_full"],
                            "score_per_rune": h0["score_per_rune"],
                            "stream_name": st_name,
                            "key_offset": h0["key_offset"],
                            "is_k36": ("K36" in m_name),
                        }

        # Adjudicate top candidate of this segment/T7-window via verify_solution.py 12-register panel!
        rad_win = radar36 if best_rec.get("is_k36") else radar29
        k_off = max(0, best_rec["key_offset"] - 20)
        k_slice = rad_win.corp_np[k_off : k_off + 460]
        lm_win = rad_win.profiles[best_rec["profile_id"]]
        u_s = lm_win["u30"] if best_rec["A_plain"] == 30 else lm_win["u29"]
        b_s = lm_win["b30"] if best_rec["A_plain"] == 30 else lm_win["b29"]
        dec_p = decode_slice_viterbi(
            c_runes, k_slice, best_rec["ctype"], best_rec["M"], best_rec["rel"], best_rec["atbash"], best_rec["A_plain"], u_s, b_s
        )
        vs_res = adj.adjudicate_plain(dec_p, n_trials=len(targets) * len(modes) * 24, ctype=best_rec["ctype"], stage1_z=best_rec["z_full"])
        z_over_paired_null = round((best_rec["z_full"] - null_z_mean) / null_z_sd, 3)
        clears = (
            len(dec_p) >= 45
            and best_rec["z_full"] > bonf_z_gate
            and z_over_paired_null > 8.5
            and bool(vs_res["clears_bonferroni"])
        )

        row = {
            "target_id": tgt["id"],
            "kind": tgt["kind"],
            "length": len(c_runes),
            "best_mode": best_rec["mode"],
            "best_register": best_rec["register"],
            "best_stream": best_rec["stream_name"],
            "key_offset": best_rec["key_offset"],
            "stage1_z_full": best_rec["z_full"],
            "z_over_24_paired_nulls": z_over_paired_null,
            "panel_r36_pmax": round(float(vs_res["pmax"]), 3),
            "panel_r36_bonf_bar": round(float(vs_res["panel_bar_bonf"]), 3),
            "panel_best_reg": vs_res["preg"],
            "clears_all_bonferroni_gates": clears,
        }
        target_summaries.append(row)
        if clears:
            clearing_hits.append({**row, "decoded_plain_indices": dec_p})
        if (ti + 1) % 10 == 0 or ti + 1 == len(targets):
            print(
                f"[Wave2A] {ti+1}/{len(targets)} targets swept ({tgt['id']}: z={row['stage1_z_full']:.2f}, "
                f"z_null24={z_over_paired_null:+.2f}, pmax={row['panel_r36_pmax']}/{row['panel_r36_bonf_bar']})",
                flush=True,
            )

    urgent_lock = None
    if clearing_hits:
        urgent_lock = mint_emergency_lp2_lock(clearing_hits, "WAVE2A")

    del radar29, radar36
    if torch is not None:
        torch.cuda.empty_cache()

    report = {
        "packet_id": "13A_WAVE2A_LP2_106BOOK_VSILENT36_REPORT",
        "version": "4.0.0-WAVE2A-COMPLETED",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classification": "PUBLIC_OPEN_SOURCE_RELEASE_2026_12_21",
        "elapsed_sec": round(time.time() - t0, 2),
        "lp2_trust_anchor_sha256": EXPECT_LP2_SHA256,
        "corpus_summary": {k: v for k, v in meta.items() if not k.startswith("streams")},
        "planted_positive_power_certificate": cal_res,
        "paired_24_doublet_null_calibration": {
            "num_paired_nulls": 24,
            "mean_max_z": round(null_z_mean, 4),
            "sd_max_z": round(null_z_sd, 4),
            "empirical_max_z": round(null_z_max, 4),
            "bonferroni_z_gate": round(bonf_z_gate, 4),
            "null_samples": null_controls_24,
        },
        "total_vram_anchor_trials_evaluated": total_anchor_evals,
        "targets_swept_count": len(target_summaries),
        "clearing_breakthrough_count": len(clearing_hits),
        "max_observed_z_full": round(max(r["stage1_z_full"] for r in target_summaries), 3),
        "max_z_over_24_paired_nulls": round(max(r["z_over_24_paired_nulls"] for r in target_summaries), 3),
        "t7_continuous_cross_p15_divider_results": [r for r in target_summaries if r["kind"].startswith("T7_")],
        "per_target_results": target_summaries,
        "urgent_priority_lock": urgent_lock,
    }
    out_p = os.path.join(PRIV_ROOT, "13A_WAVE2A_LP2_106BOOK_VSILENT36_REPORT.json")
    json.dump(report, open(out_p, "w", encoding="utf-8"), indent=2)
    print("WAVE2A_REPORT_READY:", out_p, flush=True)


if __name__ == "__main__":
    main()
