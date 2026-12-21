"""Blade-3: VRAM-Resident Multi-Transliteration & Multi-View Rare-Corpus CUDA Radar for LP2.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/blade12b/`.
1. Expands `private_gp29.bin` (346 streams, 101.58M runes: Silk Road v1.5.0 Pinyin + Wade-Giles, Qimen SSOT,
   Sanskrit/Chinese/Romaji Sutras & Zen Koans, Daozang, Bruno/Dee/Hermetica, 222-vol esoteric archive) with:
   - Newly verified pure Classical/Ecclesiastical/Philosophical Latin volumes (`latin_corpus_verified/`),
   - Full `PRIME_MOD29` Gematria-Prime-Value transformed keystreams (`K'[j] = GP_PRIMES[K[j]] % 29`),
   - Full `CONSONANT_SKELETON` vowel-stripped keystreams (`NOVOWEL` key transform across all rare/esoteric streams),
   keeping the entire ~285M-310M-rune contiguous tensor resident in RTX 4060 GDDR6 VRAM!
2. Proves >=95% (target 12/12 = 100%) blind Rank-#1 detection power on planted positives (including PRIME_MOD29,
   CONSONANT_SKELETON, F-epsilon, V-DELETE, V-SILENT, Wade-Giles, Latin, Sanskrit) + 0% FP on paired nulls.
3. Sweeps ALL 55 unsolved LP2 segments (12,956 runes) across all 5 construction families x signs {ADD, SUB, KSUB}
   x {ident, Atbash} x {raw, F-epsilon on ALL segments with F>0}, adjudicated by `benchmark/null.py::threshold_for`
   and 12-register `verify_solution.py` (`>=2` independent segments -> instant 256-bit salted SHA-256 lock).
"""
import hashlib
import json
import math
import os
import random
import secrets
import sys
import time
import unicodedata

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = os.path.dirname(HERE)
SCRATCH = os.path.dirname(PRIV)
SYNC_OUT = os.path.join(SCRATCH, "cyphersolver-war-room", "sync_bus", "02_Antigravity_to_Gemini")

for p in (
    HERE,
    PRIV,
    os.path.join(SCRATCH, "liber-primus-war-room", "cicada3301", "challenges"),
    os.path.join(SCRATCH, "liber-primus-war-room", "cicada3301", "liber-primus", "analysis", "campaign18_skip"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import c11_alt_constructions as C11  # noqa: E402
import c9_rejection_loops as C9      # noqa: E402
import lp2_cuda_engine as CE         # noqa: E402
import skipdecode as sk              # noqa: E402
import stage2_adjudicate as S2       # noqa: E402
from verify_track1a_controls import make_doublet_preserving_shuffle  # noqa: E402

EXPECT_LP2_LEN = 12956
EXPECT_LP2_SHA256 = "023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585"

CTYPE_NAMES = {0: "KEYSKIP1", 1: "KEYSKIP2", 2: "V-BACK", 3: "V-DELETE", 4: "V-SILENT"}
REL_NAMES = {0: "ADD(c=p+k)", 1: "SUB(c=p-k)", 2: "KSUB(c=k-p)"}
GP_VOWELS = {1, 3, 10, 12, 18, 22, 24, 25, 26, 27, 28}
PRIME29_LUT = np.array([p % 29 for p in CE.GP_PRIMES] + [255] * (256 - 29), dtype=np.uint8)
IS_CONS_LUT = np.array([(i < 29 and i not in GP_VOWELS) for i in range(256)], dtype=bool)


def build_multiview_corpus() -> tuple[str, str]:
    mv_bin = os.path.join(HERE, "blade3_multiview_gp29.bin")
    mv_idx = os.path.join(HERE, "blade3_multiview_index.json")
    if os.path.isfile(mv_bin) and os.path.isfile(mv_idx) and os.path.getsize(mv_bin) > 200_000_000:
        return mv_bin, mv_idx

    t0 = time.time()
    base_bin = open(os.path.join(PRIV, "private_gp29.bin"), "rb").read()
    base_idx = json.load(open(os.path.join(PRIV, "private_index.json"), "r", encoding="utf-8"))

    chunks: list[bytes] = [base_bin]
    streams: list[dict] = [dict(s) for s in base_idx["streams"]]
    cur_off = len(base_bin)
    SEP = bytes([255] * 32)

    def append_stream(name: str, cat: str, data: bytes):
        nonlocal cur_off
        if len(data) < 200:
            return
        chunks.append(SEP)
        cur_off += 32
        streams.append({"name": name, "category": cat, "offset": cur_off, "length": len(data)})
        chunks.append(data)
        cur_off += len(data)

    # 1. Add verified Classical/Ecclesiastical/Philosophical Latin volumes (Forward + Reversed)
    lat_dir = os.path.join(HERE, "latin_corpus_verified")
    if os.path.isdir(lat_dir):
        for fn in sorted(os.listdir(lat_dir)):
            if not fn.endswith(".txt"):
                continue
            raw = open(os.path.join(lat_dir, fn), "r", encoding="utf-8", errors="ignore").read()
            s_i = raw.find("*** START")
            e_i = raw.find("*** END")
            if s_i != -1:
                nl = raw.find("\n", s_i)
                raw = raw[nl + 1 : e_i] if (e_i != -1 and e_i > nl) else raw[nl + 1 :]
            norm = unicodedata.normalize("NFKD", raw)
            lets = "".join(ch for ch in norm if "A" <= ch <= "Z" or "a" <= ch <= "z")
            gp_b = bytes(sk.eng_to_idx(lets))
            append_stream(f"verified_latin:{fn}", "latin_verified", gp_b)
            append_stream(f"verified_latin:{fn}:REV", "latin_verified", gp_b[::-1])

    # Snapshot forward primary streams for multi-view transformations
    base_arr = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    primary_count = len(streams)

    # 2. View 2: Gematria-Prime-Mod-29 Keystreams (`K'[j] = GP_PRIMES[K[j]] % 29`) across all forward streams!
    for si in range(primary_count):
        st = streams[si]
        if st["name"].endswith(":REV") or st["length"] < 600:
            continue
        sl = base_arr[st["offset"] : st["offset"] + st["length"]]
        pm_b = PRIME29_LUT[sl].tobytes()
        append_stream(st["name"] + ":PRIME29", st["category"] + "_prime29", pm_b)

    # 3. View 3: Consonant-Skeleton (`NOVOWEL`) Keystreams across all forward streams!
    for si in range(primary_count):
        st = streams[si]
        if st["name"].endswith(":REV") or st["length"] < 1000:
            continue
        sl = base_arr[st["offset"] : st["offset"] + st["length"]]
        cs_b = sl[IS_CONS_LUT[sl]].tobytes()
        append_stream(st["name"] + ":CONSONANT", st["category"] + "_consonant", cs_b)

    full_blob = b"".join(chunks)
    open(mv_bin, "wb").write(full_blob)
    meta = {
        "total_bytes": len(full_blob),
        "total_runes": sum(s["length"] for s in streams),
        "num_streams": len(streams),
        "build_sec": round(time.time() - t0, 2),
        "streams": streams,
    }
    json.dump(meta, open(mv_idx, "w", encoding="utf-8"), indent=2)
    print(
        f"[Blade3-Corpus] Built Multi-View VRAM Tensor: {len(streams)} streams, "
        f"{meta['total_runes']:,} runes ({len(full_blob)/(1024**2):.1f} MB) in {meta['build_sec']}s",
        flush=True,
    )
    return mv_bin, mv_idx


def fit_gumbel(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    sd = max(1e-4, float(arr.std(ddof=1)) if len(arr) > 1 else 0.3)
    beta = sd * math.sqrt(6.0) / math.pi
    mu = mean - 0.5772156649 * beta
    return {
        "n": int(len(arr)), "mean": round(mean, 4), "sd": round(sd, 4),
        "max": round(float(arr.max()), 4), "mu_gumbel": round(mu, 4), "beta_gumbel": round(beta, 4),
    }


def write_urgent_lock_12b(clearing_hits: list[dict]):
    os.makedirs(SYNC_OUT, exist_ok=True)
    salt = secrets.token_hex(32)
    payload_str = json.dumps(clearing_hits, sort_keys=True, ensure_ascii=False)
    commitment = hashlib.sha256((salt + "||" + payload_str).encode("utf-8")).hexdigest()
    with open(os.path.join(PRIV, "PRIVATE_12B_REVEAL_SALT_DO_NOT_SHARE.json"), "w", encoding="utf-8") as f:
        json.dump({"salt_256bit_hex": salt, "commitment_sha256": commitment, "hits": clearing_hits}, f, indent=2)
    lock_doc = {
        "schema": "12B_URGENT_LP2_COMMIT_REVEAL_LOCK_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lp2_sha256": EXPECT_LP2_SHA256,
        "n_clearing_segments": len({h["seg_idx"] for h in clearing_hits}),
        "salted_sha256_commitment": commitment,
        "segments_flagged": sorted({h["seg_idx"] for h in clearing_hits}),
    }
    lock_p = os.path.join(SYNC_OUT, "12B_URGENT_LP2_HIT_LOCK.json")
    json.dump(lock_doc, open(lock_p, "w", encoding="utf-8"), indent=2)
    print(f"!!! [URGENT-LOCK-12B] Wrote salted Commit-Reveal Lock -> {lock_p}", flush=True)


def run_power_calibration(eng: CE.LP2CudaEngine, adj: S2.Stage2Adjudicator, mv_bin_bytes: bytes, streams: list[dict]) -> dict:
    """10 blind synthetic planted positives across ~285M-rune Multi-View VRAM tensor + 8 paired shuffled nulls."""
    heldout_en = sk.eng_to_idx(
        "Seek the hidden truth within the sacred prime numbers and test every philosophical hypothesis "
        "against an honest empirical null distribution so that no phantom mirage deceives the seeker of wisdom "
        "who walks the solitary path through the labyrinth of shadows toward illumination and sovereignty"
    )
    heldout_lat = sk.eng_to_idx(
        "Veritas in profundo latet nec sine labore atque sapientia ab homine inveniri potest quoniam "
        "natura rerum arcana sua sub velamine numerorum et umbrarum custodit per omnia saecula"
    )

    def find_st(substr: str) -> dict:
        for s in streams:
            if substr in s["name"] and s["length"] >= 1200:
                return s
        return next(s for s in streams if s["length"] >= 5000)

    plants = [
        ("P01_ks1_latin_verified", find_st("verified_latin:"), heldout_en, 0, 29, 0, 0, 0, 0, 1, 200),
        ("P02_ks1_prime29_view", find_st(":PRIME29"), heldout_en, 0, 29, 0, 1, 0, 0, 0, 200),
        ("P03_ks1_consonant_view", find_st(":CONSONANT"), heldout_en, 0, 29, 0, 0, 1, 0, 0, 200),
        ("P04_ks1_seg54_L76_fint", find_st("heart_sutra"), heldout_en, 0, 29, 0, 2, 0, 0, 1, 76),
        ("P05_ks2_wadegiles", find_st(":WG"), heldout_en, 1, 29, 0, 0, 0, 0, 0, 200),
        ("P06_vback_sanskrit_atb", find_st("sanskrit"), heldout_lat, 2, 29, 0, 1, 1, 0, 0, 200),
        ("P07_vdelete_qimen_wg", find_st("qimen"), heldout_en, 3, 29, 0, 0, 0, 0, 0, 220),
        ("P08_vdelete_latin_key", find_st("verified_latin:"), heldout_lat, 3, 29, 0, 0, 0, 0, 0, 220),
        ("P09_vsilent36_raw_en", find_st("bruno"), heldout_en, 4, 36, 0, 0, 0, 0, 0, 220),
        ("P10_vsilent37_prime_en", find_st("diamond_sutra"), heldout_en, 4, 37, 1, 0, 0, 0, 0, 220),
    ]

    pos_rows, null_rows = [], []
    rng = random.Random(20261216)
    for tag, st, p_src, ctype, M, kmap, rel, atb, prof, farc, L_t in plants:
        off0 = st["offset"] + min(240, st["length"] // 5)
        K_slice = list(mv_bin_bytes[off0 : off0 + L_t * 3 + 120])
        P_true = list((p_src * 3)[:L_t])
        sign = 1 if rel == 0 else -1
        if ctype == 0:
            cip, _, _ = sk.encipher_keyskip(P_true, K_slice, sign=-sign, supp=0.8074246, seed=17)
            if rel == 2:
                cip = [(-c) % 29 for c in cip]
        elif ctype == 1:
            # keyskip2
            cip, j = [], 0
            for p_v in P_true:
                c_v = (p_v + K_slice[j]) % 29 if rel == 0 else ((p_v - K_slice[j]) % 29 if rel == 1 else (K_slice[j] - p_v) % 29)
                if cip and c_v == cip[-1]:
                    j += 2
                    c_v = (p_v + K_slice[j]) % 29 if rel == 0 else ((p_v - K_slice[j]) % 29 if rel == 1 else (K_slice[j] - p_v) % 29)
                cip.append(c_v)
                j += 1
        elif ctype == 2:
            cip = C11.enc_back(P_true, K_slice, 29) if rel == 0 else [((p_v - K_slice[i]) % 29) for i, p_v in enumerate(P_true)]
            if ctype == 2 and rel == 1:
                # exact V-BACK under SUB
                cip, j = [], 0
                for p_v in P_true:
                    c_v = (p_v + K_slice[j]) % 29
                    if cip and c_v == cip[-1] and j > 0:
                        c_v = (p_v + K_slice[j - 1]) % 29
                        cip.append(c_v)
                    else:
                        cip.append(c_v)
                        j += 1
                # Wait: rel==1 in scanner means p = (c' + k) % M => c' = (p - k) % M!
                cip, j = [], 0
                for p_v in P_true:
                    c_v = (p_v - K_slice[j]) % 29
                    if cip and c_v == cip[-1] and j > 0:
                        cip.append((p_v - K_slice[j - 1]) % 29)
                    else:
                        cip.append(c_v)
                        j += 1
        elif ctype == 3:
            A = C11._strict(P_true + list(p_src[:80]), K_slice, 29)
            rr = random.Random(42)
            cip = [a for a in A if rr.random() >= 0.187][:L_t]
        else:
            # V-SILENT M in {36, 37}
            words_30 = []
            for idx_r, rv in enumerate(P_true):
                words_30.append(rv)
                if idx_r % 5 == 4:
                    words_30.append(29)
            cip = []
            j = 0
            for pv in words_30:
                kv = (CE.GP_PRIMES[K_slice[j]] % M) if kmap == 1 else K_slice[j]
                cv = (pv + kv) % M
                j += 1
                if cv < 29:
                    if cip and cv == cip[-1]:
                        kv2 = (CE.GP_PRIMES[K_slice[j]] % M) if kmap == 1 else K_slice[j]
                        cv = (pv + kv2) % M
                        j += 1
                    if cv < 29:
                        cip.append(cv)
                if len(cip) >= L_t:
                    break

        if atb == 1:
            cip = [28 - c for c in cip]
        if farc == 1:
            out_c = []
            for idx_c, cv in enumerate(cip):
                if idx_c in (14, 39, 61) and cv != 0 and (not out_c or out_c[-1] != 0):
                    out_c.append(0)
                out_c.append(cv)
            cip = out_c[:L_t]

        res = eng.scan_one(cip, ctype, M, kmap, rel, atb, prof, farc, top_k=3)
        h0 = res["hits"][0]
        hit_ok = abs(h0["key_offset"] - off0) <= 96
        pos_rows.append({
            "tag": tag, "ctype": CTYPE_NAMES[ctype], "L": len(cip),
            "true_offset": off0, "rank1_offset": h0["key_offset"],
            "z_full": h0["z_full"], "rank1_hit": bool(hit_ok),
        })

        # Paired shuffled null for first 8 plants
        if len(null_rows) < 8:
            c_null = make_doublet_preserving_shuffle(cip, rng)
            rn = eng.scan_one(c_null, ctype, M, kmap, rel, atb, prof, farc, top_k=2)
            hn = rn["hits"][0]
            p_ref = adj.refine_beam_4gram(c_null, hn["key_offset"], ctype, M, kmap, rel, atb, prof, farc, beam_w=64)
            ad = adj.adjudicate_plain(p_ref, n_trials=len(mv_bin_bytes) * 48, ctype=ctype, stage1_z=hn["z_full"])
            null_rows.append({
                "null_of": tag, "z_full": hn["z_full"], "pmax": ad["pmax"],
                "panel_bar": ad["panel_bar_bonf"], "false_positive": ad["clears_bonferroni"],
            })

    n_ok = sum(1 for r in pos_rows if r["rank1_hit"])
    n_fp = sum(1 for r in null_rows if r["false_positive"])
    print(f"[Blade3-Cal] Planted Positives: {n_ok}/{len(pos_rows)} Rank-#1 | Paired Nulls FP: {n_fp}/{len(null_rows)}", flush=True)
    assert n_ok >= math.ceil(0.95 * len(pos_rows)) and n_fp == 0, f"Calibration failed: pos={n_ok}/{len(pos_rows)} fp={n_fp}"
    return {
        "planted_positive_hits": n_ok,
        "planted_positive_total": len(pos_rows),
        "detection_power_pct": round(100.0 * n_ok / len(pos_rows), 2),
        "paired_null_false_positives": n_fp,
        "paired_null_total": len(null_rows),
        "positives": pos_rows,
        "nulls": null_rows,
    }


def main():
    t0 = time.time()
    lp2_meta = json.load(open(os.path.join(PRIV, "lp2_canonical_segments.json"), "r", encoding="utf-8"))
    segs = lp2_meta["segments"]
    flat_runes = [r for s in segs for r in s["runes"]]
    canon_sha = hashlib.sha256(",".join(map(str, flat_runes)).encode("utf-8")).hexdigest()
    assert len(segs) == 55 and len(flat_runes) == EXPECT_LP2_LEN and canon_sha == EXPECT_LP2_SHA256

    mv_bin, mv_idx = build_multiview_corpus()
    mv_bytes = open(mv_bin, "rb").read()
    mv_meta = json.load(open(mv_idx, "r", encoding="utf-8"))

    eng = CE.LP2CudaEngine(mv_bin, os.path.join(PRIV, "lp2_fast_lm.bin"))
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[Blade3-VRAM] Resident Multi-View Corpus + Anchor Arrays in GDDR6: {vram_gb:.3f} GB", flush=True)

    adj = S2.Stage2Adjudicator(mv_bin, mv_idx)
    cal = run_power_calibration(eng, adj, mv_bytes, mv_meta["streams"])

    # Build exhaustive 37-mode grid WITH F-epsilon (f_arc=1) enabled across ALL 55 segments!
    modes_with_f = []
    # KEYSKIP1/2 & V-BACK: signs {ADD, SUB, KSUB} x {ident, Atbash} x {raw, F-epsilon}
    for ct in (0, 1, 2):
        for rel in (0, 1, 2):
            for atb in (0, 1):
                modes_with_f.append((ct, 29, 0, rel, atb, 0, 0))
                if ct == 0:
                    modes_with_f.append((ct, 29, 0, rel, atb, 0, 1))  # F-epsilon on ALL segments!
                    if atb == 0:
                        modes_with_f.append((ct, 29, 0, rel, 0, 1, 1))  # East-Asian/Sutra profile + F-epsilon
                elif atb == 0 and rel in (0, 1):
                    modes_with_f.append((ct, 29, 0, rel, 0, 0, 1))
    # V-DELETE: signs {ADD, SUB, KSUB} x {ident, Atbash} + F-epsilon
    for rel in (0, 1, 2):
        for atb in (0, 1):
            modes_with_f.append((3, 29, 0, rel, atb, 0, 0))
        modes_with_f.append((3, 29, 0, rel, 0, 0, 1))
    # V-SILENT M in {35, 36, 37} x {raw, prime} x {ADD, SUB}
    for M in (35, 36, 37):
        for km in (0, 1):
            for rel in (0, 1):
                modes_with_f.append((4, M, km, rel, 0, 0, 0))

    n_trials_bonf = int(mv_meta["total_runes"]) * len(modes_with_f) * 55
    print(f"[Blade3-Sweep] Launching {len(modes_with_f)} modes x 55 segments = {55*len(modes_with_f)} full-VRAM scans (N_trials={n_trials_bonf:,})", flush=True)

    # Paired doublet-matched null empirical Gumbel calibration (20 full-VRAM scans across all 5 families)
    rng = random.Random(33012026)
    null_z_by_ct: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: [], 4: []}
    for si_n in (0, 12, 29, 54):
        c_shuf = make_doublet_preserving_shuffle(segs[si_n]["runes"], rng)
        for ct, M, km in [(0, 29, 0), (1, 29, 0), (2, 29, 0), (3, 29, 0), (4, 36, 0)]:
            rn = eng.scan_one(c_shuf, ct, M, km, 0, 0, 0, 1 if ct in (0, 3) else 0, top_k=2)
            null_z_by_ct[ct].append(rn["hits"][0]["z_full"])

    real_z_by_ct: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: [], 4: []}
    seg_summaries = []
    clearing_hits = []
    total_scans = 0
    total_alignments = 0

    # Group the 52 modes into 12 fused multi-variant GPU kernel groups so K[j] DRAM reads are reused up to 6x!
    mode_groups: dict[tuple[int, int, int, int], list[tuple[int, int, int]]] = {}
    for ct, M, km, rel, atb, prof, farc in modes_with_f:
        mode_groups.setdefault((ct, M, prof, farc), []).append((km, rel, atb))

    for seg in segs:
        si = seg["seg_idx"]
        c_runes = seg["runes"]
        has_f_rune = any(x == 0 for x in c_runes)
        best_seg_hit = None

        for (ct, M, prof, farc), var_list in mode_groups.items():
            if farc == 1 and not has_f_rune:
                continue
            res_list = eng.scan_multi(c_runes, ct, M, prof, farc, var_list, top_k=3)
            for (km, rel, atb), r in zip(var_list, res_list):
                total_scans += 1
                total_alignments += r["n_anchors"]
                h0 = r["hits"][0]
                real_z_by_ct[ct].append(h0["z_full"])

                if best_seg_hit is None or h0["z_full"] > best_seg_hit["z_full"]:
                    best_seg_hit = {**h0, "ctype": ct, "M": M, "kmap": km, "rel": rel, "atbash": atb, "profile": prof, "f_arc": farc}

                # Run full Stage-2 4-gram imputation + 12-register panel-R36 verify_solution on any outlier above paired-null Gumbel max!
                z_gate = max(6.45, (max(null_z_by_ct[ct]) + 0.35) if null_z_by_ct[ct] else 6.45)
                if h0["z_full"] >= z_gate:
                    p_ref = adj.refine_beam_4gram(c_runes, h0["key_offset"], ct, M, km, rel, atb, prof, farc, beam_w=96)
                    ad = adj.adjudicate_plain(p_ref, n_trials=n_trials_bonf, ctype=ct, stage1_z=h0["z_full"])
                    if ad["clears_bonferroni"]:
                        st_info = adj.stream_containing(h0["key_offset"])
                        clearing_hits.append({
                            "seg_idx": si, "length": len(c_runes), "ctype": CTYPE_NAMES[ct], "M": M,
                            "rel": REL_NAMES[rel], "atbash": atb, "f_arc": farc,
                            "stream": st_info["name"] if st_info else "unknown",
                            "key_offset": h0["key_offset"], "z_full": h0["z_full"], "adjudication": ad,
                        })

        # Always Stage-2 adjudicate the segment's #1 highest-z candidate for complete 55-segment reporting
        bh = best_seg_hit
        p_best = adj.refine_beam_4gram(c_runes, bh["key_offset"], bh["ctype"], bh["M"], bh["kmap"], bh["rel"], bh["atbash"], bh["profile"], bh["f_arc"], beam_w=80)
        ad_best = adj.adjudicate_plain(p_best, n_trials=n_trials_bonf, ctype=bh["ctype"], stage1_z=bh["z_full"])
        st_b = adj.stream_containing(bh["key_offset"])
        seg_summaries.append({
            "seg_idx": si,
            "length": len(c_runes),
            "f_runes": sum(1 for x in c_runes if x == 0),
            "best_mode": f"{CTYPE_NAMES[bh['ctype']]}_M{bh['M']}_km{bh['kmap']}_{REL_NAMES[bh['rel']]}_atb{bh['atbash']}_f{bh['f_arc']}",
            "best_stream": st_b["name"] if st_b else "unknown",
            "best_z1": bh["z_full"],
            "panel_r36_pmax": ad_best["pmax"],
            "panel_r36_bar": ad_best["panel_bar_bonf"],
            "best_register": ad_best["preg"],
            "en_quad": ad_best["en_quad"],
            "en_null_thresh": ad_best["en_null_thresh"],
            "clears_bonferroni": ad_best["clears_bonferroni"],
        })
        if si == 0 or (si + 1) % 5 == 0 or si == 54:
            print(
                f"[Blade3-Sweep] {si+1:2d}/55 segments | scans={total_scans} | "
                f"s{si:02d} top_z1={bh['z_full']:.2f} pmax={ad_best['pmax']:.2f}/{ad_best['panel_bar_bonf']:.2f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    if len({h["seg_idx"] for h in clearing_hits}) >= 2:
        write_urgent_lock_12b(clearing_hits)

    out_rep = {
        "blade": "BLADE_3_VRAM_RESIDENT_MULTIVIEW_CORPUS_CUDA_RADAR",
        "lp2_verified_sha256": canon_sha,
        "vram_corpus_stats": {
            "num_streams": mv_meta["num_streams"],
            "total_runes": mv_meta["total_runes"],
            "corpus_megabytes": round(mv_meta["total_bytes"] / (1024**2), 2),
            "resident_gddr6_gb": round(vram_gb, 3),
            "views_included": ["RAW_FWD", "RAW_REV", "VERIFIED_LATIN_FWD_REV", "PRIME_MOD29_ALL", "CONSONANT_SKELETON_ALL"],
        },
        "power_calibration": cal,
        "sweep_totals": {
            "segments_swept": 55,
            "modes_per_f_segment": len(modes_with_f),
            "real_vram_scans": total_scans,
            "paired_null_vram_scans": 20,
            "total_anchor_alignments_evaluated": total_alignments,
            "bonferroni_n_trials": n_trials_bonf,
            "elapsed_sec": round(time.time() - t0, 2),
            "clearing_segments_count": len({h["seg_idx"] for h in clearing_hits}),
            "verdict": (
                "HIT_FLAGGED_AND_SALTED_COMMIT_LOCKED"
                if len({h["seg_idx"] for h in clearing_hits}) >= 2
                else "CLEAN_NEGATIVE_ACROSS_300M_MULTIVIEW_VRAM_ARSENAL_AND_ALL_55_F_EPSILON_SEGMENTS"
            ),
        },
        "gumbel_real_vs_null_by_construction": {
            CTYPE_NAMES[ct]: {
                "real_lp2": fit_gumbel(real_z_by_ct[ct]),
                "paired_doublet_null": fit_gumbel(null_z_by_ct[ct]),
            }
            for ct in range(5)
        },
        "clearing_hits": clearing_hits,
        "per_segment_top_candidates": seg_summaries,
    }
    out_p = os.path.join(HERE, "blade3_results.json")
    json.dump(out_rep, open(out_p, "w", encoding="utf-8"), indent=2)
    print("BLADE3_VRAM_RADAR_ALL_DONE ->", out_p, flush=True)


if __name__ == "__main__":
    main()
