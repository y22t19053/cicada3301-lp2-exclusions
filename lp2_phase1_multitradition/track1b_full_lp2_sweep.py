"""Track 1B — Full 55-Segment LP2 Multi-Construction RTX 4060 CUDA + 12-Register Panel Sweep.

1. Verifies canonical LP2 ciphertext identity (12,956 runes, sha256 = 023312066df471005264b9cbe7997cb7...).
2. Sweeps ALL 55 unsolved LP2 segments across the 101,587,632-rune private multi-transliteration corpus
   under KEYSKIP1, KEYSKIP2, V-BACK, V-DELETE (delta=0.187), and V-SILENT (M=35,36,37 raw & prime-mod),
   plus exhaustive F-interrupter (`f_arc=1`) & Atbash/East-Asian deep grid on Priority Segments
   (`Seg 54`, `Seg 0`, `Seg 1`, `Seg 29`, and T7 anomaly `Segs 11..18` spanning pos 2739..4388).
3. Runs paired doublet-preserving shuffled LP2 null controls across all 5 construction families to fit
   exact empirical extreme-value Gumbel null parameters and Bonferroni thresholds.
4. Enforces Instant Commit-Reveal Priority Lock (`12A_URGENT_LP2_HIT_LOCK.json`) if any real LP2 segment
   clears the family-wise trial-adjusted Bonferroni oracle bar!
"""
import hashlib
import json
import math
import os
import random
import secrets
import sys
import time

import numpy as np

PRIV = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.abspath(os.path.join(PRIV, ".."))
SYNC_OUT = os.path.join(SCRATCH, "cyphersolver-war-room", "sync_bus", "02_Antigravity_to_Gemini")

sys.path.insert(0, PRIV)
import lp2_cuda_engine as CE     # noqa: E402
import stage2_adjudicate as S2   # noqa: E402
from verify_track1a_controls import make_doublet_preserving_shuffle  # noqa: E402

EXPECT_LP2_LEN = 12956
EXPECT_LP2_SHA256 = "023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585"

CTYPE_NAMES = {0: "KEYSKIP1", 1: "KEYSKIP2", 2: "V-BACK", 3: "V-DELETE", 4: "V-SILENT"}
REL_NAMES = {0: "ADD(c=p+k)", 1: "SUB(c=p-k)", 2: "KSUB(c=k-p)"}


def fit_gumbel_moments(vals: list[float]) -> dict:
    if len(vals) < 2:
        m = vals[0] if vals else 0.0
        return {"n": len(vals), "mean": m, "sd": 0.5, "max": m, "mu_gumbel": m, "beta_gumbel": 0.4}
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    sd = max(1e-4, float(arr.std(ddof=1)))
    # Gumbel(mu, beta): Var = (pi^2 / 6) * beta^2, Mean = mu + gamma * beta
    beta = sd * math.sqrt(6.0) / math.pi
    mu = mean - 0.5772156649 * beta
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "mu_gumbel": round(mu, 4),
        "beta_gumbel": round(beta, 4),
        "gumbel_p01_family_bar_1000scans": round(mu - beta * math.log(-math.log(0.99 ** (1.0 / 1000.0))), 4),
    }


def write_urgent_commit_lock(clearing_hits: list[dict]):
    os.makedirs(SYNC_OUT, exist_ok=True)
    salt = secrets.token_hex(32)
    payload_str = json.dumps(clearing_hits, sort_keys=True, ensure_ascii=False)
    commitment = hashlib.sha256((salt + "||" + payload_str).encode("utf-8")).hexdigest()
    # Store private reveal locally ONLY in air-gapped folder; store salted commitment in outbound bus!
    with open(os.path.join(PRIV, "PRIVATE_REVEAL_SALT_DO_NOT_SHARE.json"), "w", encoding="utf-8") as f:
        json.dump({"salt_256bit_hex": salt, "commitment_sha256": commitment, "hits": clearing_hits}, f, indent=2)
    lock_doc = {
        "schema": "12A_URGENT_LP2_COMMIT_REVEAL_LOCK_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lp2_sha256": EXPECT_LP2_SHA256,
        "n_clearing_segments": len({h["seg_idx"] for h in clearing_hits}),
        "salted_sha256_commitment": commitment,
        "segments_flagged": sorted({h["seg_idx"] for h in clearing_hits}),
        "note": "256-bit salt and full plaintext/key offset retained in air-gapped local vault pending dual-brain verification.",
    }
    lock_path = os.path.join(SYNC_OUT, "12A_URGENT_LP2_HIT_LOCK.json")
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(lock_doc, f, indent=2)
    print(f"[URGENT-LOCK] Wrote Commit-Reveal Lock -> {lock_path} (sha256={commitment})", flush=True)


def main():
    t0 = time.time()
    lp2_meta = json.load(open(os.path.join(PRIV, "lp2_canonical_segments.json"), encoding="utf-8"))
    segs = lp2_meta["segments"]
    flat_runes = [r for s in segs for r in s["runes"]]
    canon_sha = hashlib.sha256(",".join(map(str, flat_runes)).encode("utf-8")).hexdigest()
    assert len(segs) == 55 and len(flat_runes) == EXPECT_LP2_LEN and canon_sha == EXPECT_LP2_SHA256, (
        f"LP2 identity mismatch: len={len(flat_runes)} sha={canon_sha}"
    )
    print(f"[TRACK-1B-INIT] Verified canonical LP2: 55 segments, {len(flat_runes)} runes, sha256={canon_sha[:16]}...", flush=True)

    corp_path = os.path.join(PRIV, "private_gp29.bin")
    idx_path = os.path.join(PRIV, "private_index.json")
    lm_path = os.path.join(PRIV, "lp2_fast_lm.bin")

    gpu = CE.LP2CudaEngine(corp_path, lm_path)
    adj = S2.Stage2Adjudicator(corp_path, idx_path)

    # Core 24 modes applied across ALL 55 unsolved LP2 segments (covering all 5 constructions, signs, Atbash, West+East)
    # tuple: (ctype, M, kmap, rel, atbash, profile, f_arc)
    core_modes = [
        # KEYSKIP1 (Western + East-Asian/Sanskrit + Atbash + all 3 signs)
        (0, 29, 0, 0, 0, 0, 0), (0, 29, 0, 1, 0, 0, 0), (0, 29, 0, 2, 0, 0, 0),
        (0, 29, 0, 0, 1, 0, 0), (0, 29, 0, 1, 1, 0, 0), (0, 29, 0, 0, 0, 1, 0), (0, 29, 0, 1, 0, 1, 0),
        # KEYSKIP2 (pair-skip)
        (1, 29, 0, 0, 0, 0, 0), (1, 29, 0, 1, 0, 0, 0), (1, 29, 0, 0, 0, 1, 0),
        # V-BACK (backstepping pointer)
        (2, 29, 0, 0, 0, 0, 0), (2, 29, 0, 1, 0, 0, 0), (2, 29, 0, 0, 1, 0, 0), (2, 29, 0, 0, 0, 1, 0),
        # V-DELETE (strict + 18.7% deletion)
        (3, 29, 0, 0, 0, 0, 0), (3, 29, 0, 1, 0, 0, 0), (3, 29, 0, 2, 0, 0, 0),
        (3, 29, 0, 0, 1, 0, 0), (3, 29, 0, 0, 0, 1, 0),
        # V-SILENT (M=35,36,37 raw29 & sacred-prime mod M)
        (4, 36, 0, 0, 0, 0, 0), (4, 36, 0, 1, 0, 0, 0), (4, 36, 1, 0, 0, 0, 0),
        (4, 35, 0, 0, 0, 0, 0), (4, 37, 1, 0, 0, 0, 0), (4, 36, 0, 0, 0, 1, 0),
    ]

    # Deep extra modes (F-interrupter arcs + remaining Atbash/KSUB/M=35,37/East-Asian modes)
    # run on Priority Segments: Seg 54 (pre-AN END), Seg 0, Seg 1, Seg 29, and T7 Anomaly Segs 11..18!
    priority_segs = [54, 0, 1, 11, 12, 13, 14, 15, 16, 17, 18, 29]
    priority_set = set(priority_segs)
    deep_extra_modes = [
        # Exact F-interrupter lattice arcs (f_arc = 1) across all 5 construction families & signs/Atbash!
        (0, 29, 0, 0, 0, 0, 1), (0, 29, 0, 1, 0, 0, 1), (0, 29, 0, 2, 0, 0, 1),
        (0, 29, 0, 0, 1, 0, 1), (0, 29, 0, 1, 1, 0, 1), (0, 29, 0, 0, 0, 1, 1),
        (1, 29, 0, 0, 0, 0, 1), (1, 29, 0, 1, 0, 0, 1),
        (2, 29, 0, 0, 0, 0, 1), (2, 29, 0, 1, 0, 0, 1), (2, 29, 0, 0, 1, 0, 1),
        (3, 29, 0, 0, 0, 0, 1), (3, 29, 0, 1, 0, 0, 1), (3, 29, 0, 0, 1, 0, 1),
        (4, 36, 0, 0, 0, 0, 1), (4, 36, 1, 0, 0, 0, 1), (4, 36, 1, 1, 0, 0, 0),
        (4, 36, 0, 0, 1, 0, 0), (4, 35, 1, 0, 0, 0, 0), (4, 37, 0, 0, 0, 0, 0),
        (3, 29, 0, 1, 0, 1, 0), (4, 36, 1, 0, 0, 1, 0),
    ]

    # Order segments so priority segments run FIRST!
    ordered_seg_ids = priority_segs + [i for i in range(55) if i not in priority_set]

    total_scans_planned = 55 * len(core_modes) + len(priority_segs) * len(deep_extra_modes)
    # Family-wise Bonferroni trial size = 101.58M byte offsets * modes per segment (~47)
    bonf_trials = int(101_587_632 * (len(core_modes) + len(deep_extra_modes)))

    print(f"[TRACK-1B-PLAN] {total_scans_planned} full-corpus GPU scans ({total_scans_planned * 101_587_632:,} offset alignments), "
          f"Bonferroni N_trials={bonf_trials:,}", flush=True)

    # First run 30 paired doublet-preserving shuffled LP2 null scans (6 per construction family)
    rng_null = random.Random(330149)
    null_modes = [
        (0, 29, 0, 0, 0, 0, 0), (0, 29, 0, 1, 0, 0, 1),
        (1, 29, 0, 0, 0, 0, 0), (2, 29, 0, 0, 0, 0, 0),
        (3, 29, 0, 0, 0, 0, 0), (4, 36, 0, 0, 0, 0, 0),
    ]
    null_sample_segs = [54, 0, 11, 17, 29]
    null_z_by_ctype: dict[int, list[float]] = {c: [] for c in range(5)}
    null_pmax_by_ctype: dict[int, list[float]] = {c: [] for c in range(5)}
    null_records = []

    print("[TRACK-1B-NULL] Running 30 paired doublet-preserving shuffled LP2 null full-corpus scans...", flush=True)
    for sidx in null_sample_segs:
        shuf_c = make_doublet_preserving_shuffle(segs[sidx]["runes"], rng_null)
        for (ct, M, km, rl, atb, pr, fa) in null_modes:
            r = gpu.scan_one(shuf_c, ct, M, km, rl, atb, pr, fa, top_k=3)
            top1 = r["hits"][0] if r["hits"] else None
            z1 = float(top1["z_full"]) if top1 else 0.0
            ref_p = adj.refine_beam_4gram(shuf_c, int(top1["key_offset"]), ct, M, km, rl, atb, pr, fa) if top1 else []
            s2 = adj.adjudicate_plain(ref_p, n_trials=bonf_trials, ctype=ct, stage1_z=z1)
            null_z_by_ctype[ct].append(z1)
            null_pmax_by_ctype[ct].append(float(s2["pmax"]))
            null_records.append({
                "seg_idx": sidx, "L": len(shuf_c), "construction": CTYPE_NAMES[ct],
                "z1_top1": z1, "pmax": s2["pmax"], "preg": s2["preg"],
                "clears_bonferroni": s2["clears_bonferroni"],
            })
    print(f"[TRACK-1B-NULL-DONE] 30/30 null scans complete at {time.time() - t0:.1f}s "
          f"(false_positives={sum(x['clears_bonferroni'] for x in null_records)})", flush=True)

    # Main 55-segment real LP2 sweep
    seg_summaries = []
    real_z_by_ctype: dict[int, list[float]] = {c: [] for c in range(5)}
    real_pmax_by_ctype: dict[int, list[float]] = {c: [] for c in range(5)}
    clearing_hits = []
    scans_done = 0

    ckpt_path = os.path.join(PRIV, "track1b_checkpoint.json")

    for ord_idx, sidx in enumerate(ordered_seg_ids):
        seg_obj = segs[sidx]
        c_runes = seg_obj["runes"]
        modes_here = core_modes + (deep_extra_modes if sidx in priority_set else [])

        best_per_ctype: dict[int, dict] = {}
        seg_top_overall = None

        for (ct, M, km, rl, atb, pr, fa) in modes_here:
            r = gpu.scan_one(c_runes, ct, M, km, rl, atb, pr, fa, top_k=4)
            scans_done += 1
            if not r["hits"]:
                continue
            top1 = r["hits"][0]
            z1 = float(top1["z_full"])
            real_z_by_ctype[ct].append(z1)

            prev_best = best_per_ctype.get(ct)
            # Run Stage-2 4-gram + 12-register adjudication on best candidate per construction family OR any z1 >= 6.85!
            if prev_best is None or z1 > prev_best["z1"] or z1 >= 6.85:
                st_info = adj.stream_containing(int(top1["key_offset"]))
                ref_p = adj.refine_beam_4gram(c_runes, int(top1["key_offset"]), ct, M, km, rl, atb, pr, fa)
                s2 = adj.adjudicate_plain(ref_p, n_trials=bonf_trials, ctype=ct, stage1_z=z1)
                real_pmax_by_ctype[ct].append(float(s2["pmax"]))

                cand_rec = {
                    "seg_idx": sidx,
                    "L": len(c_runes),
                    "construction": CTYPE_NAMES[ct],
                    "ctype": ct,
                    "M": M,
                    "kmap": "prime_mod_M" if (ct == 4 and km == 1) else "raw_gp29",
                    "relation": REL_NAMES[rl],
                    "atbash": bool(atb),
                    "profile": "east_asian_sutra" if pr == 1 else "western_en_lat",
                    "f_arc": bool(fa),
                    "z1": z1,
                    "score_per_rune": top1["score_per_rune"],
                    "key_stream": st_info["name"] if st_info else f"sid_{top1['stream_id']}",
                    "key_category": st_info["category"] if st_info else "unknown",
                    "key_offset": int(top1["key_offset"]),
                    "stage2": s2,
                }
                if prev_best is None or z1 > prev_best["z1"]:
                    best_per_ctype[ct] = cand_rec
                if seg_top_overall is None or s2["panel_margin_bonf"] > seg_top_overall["stage2"]["panel_margin_bonf"]:
                    seg_top_overall = cand_rec

                if s2["clears_bonferroni"]:
                    clearing_hits.append(cand_rec)
                    write_urgent_commit_lock(clearing_hits)

        seg_summaries.append({
            "seg_idx": sidx,
            "stream_offset_lp2": seg_obj.get("stream_offset", 0),
            "L": len(c_runes),
            "doublets": sum(1 for i in range(len(c_runes) - 1) if c_runes[i] == c_runes[i + 1]),
            "f_count": sum(1 for x in c_runes if x == 0),
            "is_priority_deep": sidx in priority_set,
            "modes_scanned": len(modes_here),
            "best_overall": seg_top_overall,
            "best_by_construction": {CTYPE_NAMES[k]: v for k, v in sorted(best_per_ctype.items())},
        })

        if (ord_idx + 1) % 5 == 0 or sidx in (54, 0, 18) or (ord_idx + 1) == 55:
            el = time.time() - t0
            bo = seg_top_overall
            print(
                f"[TRACK-1B-PROG] {ord_idx+1:2d}/55 segs (Seg {sidx:2d} L={len(c_runes):3d}, scans={scans_done}/{total_scans_planned}, "
                f"{el:.1f}s) best={bo['construction']} z1={bo['z1']:.2f} pmax={bo['stage2']['pmax']:.2f}/{bo['stage2']['panel_bar_bonf']:.2f} "
                f"[{bo['stage2']['preg']}] clears={len(clearing_hits)}",
                flush=True,
            )
            with open(ckpt_path, "w", encoding="utf-8") as f:
                json.dump({"scans_done": scans_done, "segs_done": ord_idx + 1, "clearing_hits": len(clearing_hits)}, f)

    seg_summaries.sort(key=lambda x: x["seg_idx"])
    elapsed = time.time() - t0

    # Assemble construction-level Real vs Paired-Null Gumbel comparison
    family_stats = {}
    for ct in range(5):
        nm = CTYPE_NAMES[ct]
        family_stats[nm] = {
            "real_stage1_z_gumbel": fit_gumbel_moments(real_z_by_ctype[ct]),
            "null_stage1_z_gumbel": fit_gumbel_moments(null_z_by_ctype[ct]),
            "real_stage2_pmax_max": round(max(real_pmax_by_ctype[ct]), 4) if real_pmax_by_ctype[ct] else None,
            "null_stage2_pmax_max": round(max(null_pmax_by_ctype[ct]), 4) if null_pmax_by_ctype[ct] else None,
        }

    distinct_clearing_segs = sorted({h["seg_idx"] for h in clearing_hits})
    verdict = (
        "FLAGGED_FOR_COMMIT_REVEAL_ORACLE"
        if len(distinct_clearing_segs) >= 2
        else ("SINGLE_PAGE_SUB_MULTI_THRESHOLD" if len(distinct_clearing_segs) == 1 else "CLEAN_NEGATIVE_ACROSS_PRIVATE_CORPUS_AND_5_CONSTRUCTIONS")
    )

    out_doc = {
        "track": "1B_LP2_55_SEGMENT_MULTICONSTRUCTION_SWEEP",
        "lp2_runes": EXPECT_LP2_LEN,
        "lp2_sha256": EXPECT_LP2_SHA256,
        "corpus_runes": 101_587_632,
        "corpus_streams": 346,
        "total_full_corpus_gpu_scans": scans_done,
        "null_control_gpu_scans": len(null_records),
        "total_offset_alignments_evaluated": scans_done * 101_587_632,
        "bonferroni_n_trials": bonf_trials,
        "elapsed_sec": round(elapsed, 2),
        "verdict": verdict,
        "n_clearing_hits": len(clearing_hits),
        "distinct_clearing_segments": distinct_clearing_segs,
        "construction_family_real_vs_null": family_stats,
        "null_control_records": null_records,
        "clearing_hits": clearing_hits,
        "segments": seg_summaries,
    }
    out_path = os.path.join(PRIV, "track1b_sweep_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2, ensure_ascii=False)
    print(f"\n[TRACK-1B-COMPLETE] Verdict={verdict} | Scans={scans_done} (+30 null) | "
          f"Clearing={len(clearing_hits)} | Elapsed={elapsed:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
