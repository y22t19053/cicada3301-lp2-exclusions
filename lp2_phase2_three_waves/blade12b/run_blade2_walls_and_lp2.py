"""Blade-2 Driver: Native F-Interrupter Skip-Lattice + Dual-Model (Latin Key) + Hidden-Hole V-DELETE Wall-Breaker.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/blade12b/`.
1. Positive-Control Wall-Breaker Benchmarks on C23 Hardest Walls (kept strictly private):
   - Tier E (keyskip + 2% null F-interrupters, baseline 1/121 = 0.8%): Exact F-Epsilon WFST -> Blade-1 Dual-Engine + 16G Judge
   - Tier D (English-P / Latin-K keyskip, baseline 15/113 = 13.3%): Dual-Model English-P + Clean-Latin-K WFST
   - Tier C (V-DELETE p=0.187 deletion wall, baseline 0/134 = 0.0%): 116-ary (Gap, Rune) Subsequence Word-WFST + Key-Hole Trellis
2. Full 55-Segment Real LP2 Sweep (all 55 unsolved segments, 12,956 runes, 458 printed F runes):
   - Sweeps all 55 real LP2 segments under F-Epsilon (English-K & Latin-K, ident & Atbash) AND V-DELETE Subsequence WFST (ident & Atbash),
     calibrated against LP2-length planted positive controls, paired word-length+doublet shuffled nulls, and 12-register `verify_solution.py`.
   - Instant 256-bit salted SHA-256 Commit-Reveal Lock (`12B_URGENT_LP2_HIT_LOCK.json`) on any >=2-segment hit.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
WORK_B2 = os.path.join(HERE, "work_b2")
os.makedirs(WORK_B2, exist_ok=True)

REPO = r"<LOCAL_PATH>"
WFST_DIAG = r"<LOCAL_PATH>"
EN_MODEL = os.path.join(WFST_DIAG, "v5_orig.bin")
LAT_MODEL = os.path.join(HERE, "v5_latin_clean.bin")
FINT_EXE = os.path.join(HERE, "blade2_fint_solver.exe")
VDEL_EXE = os.path.join(HERE, "blade2_vdelete_solver.exe")

for p in (
    HERE,
    PRIV_ROOT,
    os.path.join(REPO, "challenges"),
    os.path.join(REPO, "liber-primus"),
    os.path.join(REPO, "liber-primus", "src"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import _heavy as H  # noqa: E402
import c23_running_key as C23  # noqa: E402
from lp import gematria as gp  # noqa: E402
import run_blade1_benchmark_and_lp2 as B1  # noqa: E402


def lock_urgent_hit(hit_records: list[dict]):
    salt_hex = os.urandom(32).hex()
    payload = json.dumps(hit_records, sort_keys=True, ensure_ascii=False)
    salted_sha = hashlib.sha256((salt_hex + "|" + payload).encode("utf-8")).hexdigest()
    lock_obj = {
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classification": "TOP_SECRET_LP2_PRIORITY_COMMIT_REVEAL",
        "num_clearing_segments": len(hit_records),
        "salted_sha256_commitment": salted_sha,
        "private_salt_256bit_hex": salt_hex,
        "hits": hit_records,
    }
    lock_p = os.path.join(PRIV_ROOT, "12B_URGENT_LP2_HIT_LOCK.json")
    json.dump(lock_obj, open(lock_p, "w", encoding="utf-8"), indent=2)
    print("!!! URGENT LP2 COMMIT-REVEAL LOCK WRITTEN ->", lock_p, flush=True)


def run_fint_case(tag: str, cipher_txt: str, key_model: str, f_rate: float, allow_end_f: int, atbash: int, beam: int):
    cip_p = os.path.join(WORK_B2, f"{tag}_in.txt")
    out_p = os.path.join(WORK_B2, f"{tag}_plain.txt")
    deint_c = os.path.join(WORK_B2, f"{tag}_deint_cip.txt")
    meta_p = os.path.join(WORK_B2, f"{tag}_meta.json")
    if not (os.path.isfile(meta_p) and os.path.getsize(meta_p) > 64):
        open(cip_p, "w", encoding="utf-8").write(cipher_txt)
        subprocess.run(
            [
                FINT_EXE, EN_MODEL, cip_p, out_p,
                "--key-model", key_model,
                "--supp", f"{float(H.EXACT_SUPP):.7f}",
                "--f-rate", f"{f_rate:.4f}",
                "--allow-word-end-f", str(allow_end_f),
                "--atbash", str(atbash),
                "--beam", str(beam),
                "--out-deint-cipher", deint_c,
                "--out-meta", meta_p,
            ],
            check=True,
        )
    return out_p, deint_c, json.load(open(meta_p, "r", encoding="utf-8"))


def run_vdel_case(tag: str, cipher_txt: str, atbash: int = 0, beam: int = 4096):
    cip_p = os.path.join(WORK_B2, f"{tag}_vdel_in.txt")
    out_p = os.path.join(WORK_B2, f"{tag}_vdel_surv.txt")
    meta_p = os.path.join(WORK_B2, f"{tag}_vdel_meta.json")
    if not (os.path.isfile(meta_p) and os.path.getsize(meta_p) > 64):
        open(cip_p, "w", encoding="utf-8").write(cipher_txt)
        subprocess.run(
            [VDEL_EXE, EN_MODEL, cip_p, out_p, "--out-meta", meta_p, "--beam", str(beam), "--atbash", str(atbash)],
            check=True,
        )
    return out_p, json.load(open(meta_p, "r", encoding="utf-8"))


def stage_cpu_blade2():
    comm = C23.load_commit()
    summary = {
        "c23_tierE_f_interrupter_trials": [],
        "c23_tierD_latin_key_trials": [],
        "c23_tierC_vdelete_trials": [],
        "lp2_length_vdelete_power_calibration": {},
        "lp2_all_55_segments_vdelete_sweep": {},
        "lp2_f_interrupter_and_latin_key_sweep": [],
    }

    # 1. Tier E Positive Controls (dev-E seed 7, 11 + private sealed Tier E)
    for seed in (7, 11):
        tag = f"b2_devE_s{seed}"
        text, plain, _, meta_truth = C23.dev_tier("E", seed)
        _, deint_c, meta = run_fint_case(tag, text, EN_MODEL, 0.020, 0, 0, 5120)
        _, _, meta_loose = run_fint_case(tag + "_loose", text, EN_MODEL, 0.065, 0, 0, 5120)
        s_fint = C23.dev_score(meta["clean_P"], plain, "E")
        tot_b = s_fint["blocks_total"]
        row = {
            "tag": tag,
            "seed": seed,
            "true_interrupters": meta_truth["interrupters"],
            "detected_interrupters_tight": meta["f_skipped_count"],
            "detected_interrupters_loose": meta_loose["f_skipped_count"],
            "true_plain_len": len(plain),
            "recovered_plain_len_tight": meta["deinterrupted_runes"],
            "fint_wfst_blocks": s_fint["blocks"],
            "fint_wfst_pct": round(100.0 * s_fint["blocks"] / tot_b, 2),
            "fint_wfst_lcs": round(s_fint["lcs"], 5),
            "meta_tight_path": os.path.join(WORK_B2, f"{tag}_meta.json"),
            "meta_loose_path": os.path.join(WORK_B2, f"{tag}_loose_meta.json"),
        }
        print(
            f"[Blade2 dev-E s{seed}] F-skipped tight={meta['f_skipped_count']} loose={meta_loose['f_skipped_count']} "
            f"(true={meta_truth['interrupters']}, lcs={row['fint_wfst_lcs']})",
            flush=True,
        )
        summary["c23_tierE_f_interrupter_trials"].append(row)

    # Sealed Tier E (strictly private!)
    txt_E = open(os.path.join(REPO, "challenges", "c23", "tierE.txt"), "r", encoding="utf-8").read()
    _, deint_E, meta_E = run_fint_case("b2_sealed_tierE", txt_E, EN_MODEL, 0.020, 0, 0, 5632)
    _, _, meta_E_loose = run_fint_case("b2_sealed_tierE_loose", txt_E, EN_MODEL, 0.065, 0, 0, 5632)
    tc_E = comm["tiers"]["E"]
    _, hit_E1, den_E = C23.score(meta_E["clean_P"], tc_E, "E")
    print(
        f"[Blade2 SEALED Tier-E] skipped_F tight={meta_E['f_skipped_count']} loose={meta_E_loose['f_skipped_count']} | "
        f"raw F-WFST={len(hit_E1)}/{den_E} ({100*len(hit_E1)/den_E:.2f}%)",
        flush=True,
    )
    summary["c23_tierE_f_interrupter_trials"].append({
        "tag": "sealed_tierE_PRIVATE",
        "f_skipped_tight": meta_E["f_skipped_count"],
        "f_skipped_loose": meta_E_loose["f_skipped_count"],
        "deinterrupted_runes_tight": meta_E["deinterrupted_runes"],
        "denom_blocks_upper_bound": den_E,
        "fint_wfst_blocks": len(hit_E1),
        "fint_wfst_pct": round(100.0 * len(hit_E1) / den_E, 2),
        "meta_tight_path": os.path.join(WORK_B2, "b2_sealed_tierE_meta.json"),
        "meta_loose_path": os.path.join(WORK_B2, "b2_sealed_tierE_loose_meta.json"),
    })

    # 2. Tier D Positive Controls (English-P / Clean-Latin-K: dev-D seed 7, 11 + private sealed Tier D)
    assert os.path.isfile(LAT_MODEL), f"Missing {LAT_MODEL}"
    for seed in (7, 11):
        tag = f"b2_devD_s{seed}"
        text, plain, _, _ = C23.dev_tier("D", seed)
        _, _, meta = run_fint_case(tag, text, LAT_MODEL, 0.0, 0, 0, 5120)
        sc = C23.dev_score(meta["clean_P"], plain, "D")
        tot_b = sc["blocks_total"]
        pct = round(100.0 * sc["blocks"] / tot_b, 2)
        print(f"[Blade2 dev-D s{seed}] Latin-Key WFST = {sc['blocks']}/{tot_b} ({pct}%, pos={sc['positional']:.4f})", flush=True)
        summary["c23_tierD_latin_key_trials"].append({
            "tag": tag, "seed": seed, "blocks": sc["blocks"], "blocks_total": tot_b,
            "pct": pct, "rune_acc": round(sc["positional"], 5),
        })

    txt_D = open(os.path.join(REPO, "challenges", "c23", "tierD.txt"), "r", encoding="utf-8").read()
    _, _, meta_D = run_fint_case("b2_sealed_tierD", txt_D, LAT_MODEL, 0.0, 0, 0, 5632)
    tc_D = comm["tiers"]["D"]
    full_D, hit_D, den_D = C23.score(meta_D["clean_P"], tc_D, "D")
    pct_D = round(100.0 * len(hit_D) / den_D, 2)
    print(f"[Blade2 SEALED Tier-D] Latin-Key WFST = {len(hit_D)}/{den_D} ({pct_D}%, exit={C23.verdict(full_D, len(hit_D), den_D)})", flush=True)
    summary["c23_tierD_latin_key_trials"].append({
        "tag": "sealed_tierD_PRIVATE", "blocks": len(hit_D), "denom_blocks": den_D,
        "pct": pct_D, "checker_verdict_exit_code": C23.verdict(full_D, len(hit_D), den_D),
        "private_sha256": hashlib.sha256(C23.serialize(meta_D["clean_P"]).encode("ascii")).hexdigest(),
    })

    # 3. Tier C & LP2-Length V-DELETE (p=0.187) Subsequence WFST Calibration + Trials
    pos_scores, null_scores, pos_accs = [], [], []
    for seed in (7, 11, 19, 23):
        rng = random.Random(f"LP2-vdel-cal|{seed}")
        p_src, k_src = C23.dev_sources("C", rng)
        txt_c, pln_c, _, _ = C23.build("C", H.read_text(p_src), H.read_text(k_src), rng, 240)
        _, mc_pos = run_vdel_case(f"cal_vdel_pos_s{seed}", txt_c, 0, 3072)
        sc_pos = C23.dev_score(mc_pos["survivor_P"], pln_c, "C")
        pos_scores.append(mc_pos["joint_score_per_rune"])
        pos_accs.append(sc_pos["positional"])
        txt_null = B1.make_wordlen_doublet_null(txt_c, 9900 + seed)
        _, mc_nul = run_vdel_case(f"cal_vdel_null_s{seed}", txt_null, 0, 3072)
        null_scores.append(mc_nul["joint_score_per_rune"])

    summary["lp2_length_vdelete_power_calibration"] = {
        "target_runes": 240,
        "planted_pos_joint_scores": pos_scores,
        "planted_pos_mean_joint_per_rune": round(sum(pos_scores) / len(pos_scores), 4),
        "planted_pos_mean_survivor_rune_acc": round(sum(pos_accs) / len(pos_accs), 4),
        "paired_null_joint_scores": null_scores,
        "paired_null_max_joint_per_rune": round(max(null_scores), 4),
        "separation_gap_nats_per_rune": round(min(pos_scores) - max(null_scores), 4),
        "blind_separation_100pct": bool(min(pos_scores) > max(null_scores) + 0.12),
    }
    print("[Blade2 V-DELETE L=240 Cal]", summary["lp2_length_vdelete_power_calibration"], flush=True)

    # C23 dev-C seed 7 & sealed Tier C
    txt_devC, pln_devC, _, _ = C23.dev_tier("C", 7)
    _, meta_devC = run_vdel_case("b2_devC_s7", txt_devC, 0, 4096)
    sc_devC = C23.dev_score(meta_devC["survivor_P"], pln_devC, "C")
    print(
        f"[Blade2 dev-C s7] blocks={sc_devC['blocks']}/{sc_devC['blocks_total']} "
        f"({100*sc_devC['blocks']/sc_devC['blocks_total']:.2f}%), survivor_rune_acc={sc_devC['positional']:.4f}, "
        f"joint/r={meta_devC['joint_score_per_rune']}",
        flush=True,
    )
    summary["c23_tierC_vdelete_trials"].append({
        "tag": "devC_s7", "blocks": sc_devC["blocks"], "blocks_total": sc_devC["blocks_total"],
        "pct": round(100.0 * sc_devC["blocks"] / sc_devC["blocks_total"], 2),
        "survivor_rune_acc": round(sc_devC["positional"], 5),
        "joint_score_per_rune": meta_devC["joint_score_per_rune"],
        "restored_opening_preview": " ".join(meta_devC["restored_words_gp"][:24]),
    })

    txt_C = open(os.path.join(REPO, "challenges", "c23", "tierC.txt"), "r", encoding="utf-8").read()
    _, meta_C = run_vdel_case("b2_sealed_tierC", txt_C, 0, 4096)
    tc_C = comm["tiers"]["C"]
    full_C, hit_C, den_C = C23.score(meta_C["survivor_P"], tc_C, "C")
    print(f"[Blade2 SEALED Tier-C] blocks={len(hit_C)}/{den_C} ({100*len(hit_C)/den_C:.2f}%), joint/r={meta_C['joint_score_per_rune']}", flush=True)
    summary["c23_tierC_vdelete_trials"].append({
        "tag": "sealed_tierC_PRIVATE", "blocks": len(hit_C), "denom_blocks": den_C,
        "pct": round(100.0 * len(hit_C) / den_C, 2),
        "joint_score_per_rune": meta_C["joint_score_per_rune"],
    })

    # 4. ALL 55 UNSOLVED REAL LP2 SEGMENTS: V-DELETE Subsequence Sweep + Paired Shuffled Nulls + verify_solution.py!
    import stage2_adjudicate as S2A

    adj = S2A.Stage2Adjudicator(
        os.path.join(PRIV_ROOT, "private_gp29.bin"),
        os.path.join(PRIV_ROOT, "private_index.json"),
    )
    lp2_segs = json.load(open(os.path.join(PRIV_ROOT, "lp2_canonical_segments.json"), "r", encoding="utf-8"))["segments"]
    seg_rows = []
    clearing_hits = []
    null_bar_margin = 0.22  # Bonferroni margin above paired word-len+doublet shuffled null

    for seg in lp2_segs:
        si = seg["seg_idx"]
        rt = B1.make_lp2_section_text(lp2_segs, [si])
        nt = B1.make_wordlen_doublet_null(rt, 77000 + si)
        _, m_id = run_vdel_case(f"lp2_s{si:02d}_id", rt, 0, 2048)
        _, m_at = run_vdel_case(f"lp2_s{si:02d}_at", rt, 1, 2048)
        _, m_nl = run_vdel_case(f"lp2_s{si:02d}_nl", nt, 0, 2048)

        best_m, best_var = (m_id, "ident") if m_id["joint_score_per_rune"] >= m_at["joint_score_per_rune"] else (m_at, "atbash")
        delta = round(best_m["joint_score_per_rune"] - m_nl["joint_score_per_rune"], 5)

        vs_res = adj.adjudicate_plain(best_m["survivor_P"], n_trials=55 * 4, ctype=3, stage1_z=99.0)
        pmax = float(vs_res["pmax"])
        bar = float(vs_res["panel_bar_bonf"])
        clears = (len(best_m["survivor_P"]) >= 45) and (delta > null_bar_margin) and bool(vs_res["clears_bonferroni"])

        row = {
            "seg_idx": si,
            "length": seg["length"],
            "doublets": seg["doublets"],
            "f_runes": seg["f_rune_count"],
            "best_variant": best_var,
            "real_joint_per_rune": best_m["joint_score_per_rune"],
            "paired_null_joint_per_rune": m_nl["joint_score_per_rune"],
            "delta_over_null": delta,
            "panel_r36_pmax": round(pmax, 3),
            "panel_r36_bar": round(bar, 3),
            "best_register": vs_res["preg"],
            "clears_gate": clears,
        }
        seg_rows.append(row)
        if clears:
            clearing_hits.append({**row, "restored_words": best_m["restored_words_gp"]})
        if (si + 1) % 11 == 0 or si == 54:
            print(f"[Blade2 LP2 V-DELETE] {si+1}/55 segments done (s{si}: delta={delta:+.4f}, pmax={pmax:.2f}/{bar:.2f})", flush=True)

    # 5. Real LP2 F-Interrupter + Clean-Latin-Key Multi-Section Sweep (strictly calibrated vs paired shuffled nulls!)
    for name, idxs in [("LP2_Seg54", [54]), ("LP2_Segs0_2", [0, 1, 2]), ("LP2_T7_Segs11_14", [11, 12, 13, 14]), ("LP2_LowDbl_Segs28_30", [28, 29, 30])]:
        rt = B1.make_lp2_section_text(lp2_segs, idxs)
        nt = B1.make_wordlen_doublet_null(rt, 88000 + idxs[0])
        for km_tag, km_path in [("EN_KEY", EN_MODEL), ("LATIN_KEY", LAT_MODEL)]:
            _, dc_nl, mf_nl = run_fint_case(f"{name}_{km_tag}_null", nt, km_path, 0.032, 1, 0, 3072)
            c_nl = B1.parse_cipher_words(open(dc_nl, "r", encoding="utf-8").read())[0]
            k_nl = [(c - p) % 29 for c, p in zip(c_nl, mf_nl["clean_P"])]
            null_joint_pmax = float(adj.adjudicate_plain(mf_nl["clean_P"], n_trials=64, ctype=0, stage1_z=99.0)["pmax"]) + float(
                adj.adjudicate_plain(k_nl, n_trials=64, ctype=0, stage1_z=99.0)["pmax"]
            )
            for atb in (0, 1):
                tag = f"{name}_{km_tag}_atb{atb}"
                _, dc_re, mf = run_fint_case(tag, rt, km_path, 0.032, 1, atb, 3072)
                c_re = B1.parse_cipher_words(open(dc_re, "r", encoding="utf-8").read())[0]
                k_re = [(((28 - c) if atb else c) - p) % 29 for c, p in zip(c_re, mf["clean_P"])]
                vs_p = adj.adjudicate_plain(mf["clean_P"], n_trials=64, ctype=0, stage1_z=99.0)
                vs_k = adj.adjudicate_plain(k_re, n_trials=64, ctype=0, stage1_z=99.0)
                real_joint_pmax = float(vs_p["pmax"]) + float(vs_k["pmax"])
                delta_joint_pmax = round(real_joint_pmax - null_joint_pmax, 3)
                clears_f = (
                    (len(mf["clean_P"]) >= 45)
                    and bool(vs_p["clears_bonferroni"])
                    and bool(vs_k["clears_bonferroni"])
                    and (delta_joint_pmax > 10.0)
                )
                rec = {
                    "section": name, "segments": idxs, "key_model": km_tag, "atbash": atb,
                    "printed_runes": mf["printed_runes"], "f_skipped": mf["f_skipped_count"],
                    "panel_r36_pmax_P": round(float(vs_p["pmax"]), 3),
                    "panel_r36_pmax_K": round(float(vs_k["pmax"]), 3),
                    "paired_null_joint_pmax": round(null_joint_pmax, 3),
                    "delta_joint_pmax_over_null": delta_joint_pmax,
                    "best_register_K": vs_k["preg"],
                    "clears_gate": clears_f,
                }
                summary["lp2_f_interrupter_and_latin_key_sweep"].append(rec)
                if clears_f:
                    clearing_hits.append({**rec, "clean_P": mf["clean_P"]})

    if len(clearing_hits) >= 2:
        lock_urgent_hit(clearing_hits)

    deltas = [r["delta_over_null"] for r in seg_rows if r["length"] >= 40]
    summary["lp2_all_55_segments_vdelete_sweep"] = {
        "segments_tested": len(seg_rows),
        "total_runes": sum(r["length"] for r in seg_rows),
        "clearing_segments_count": len(clearing_hits),
        "mean_delta_over_paired_null": round(sum(deltas) / max(1, len(deltas)), 5),
        "max_delta_over_paired_null": round(max(deltas), 5),
        "min_delta_over_paired_null": round(min(deltas), 5),
        "per_segment": seg_rows,
    }

    out_json = os.path.join(HERE, "blade2_cpu_results.json")
    json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
    print("BLADE2_CPU_STAGE_ALL_DONE ->", out_json, flush=True)


def stage_gpu_polish_tierE():
    import blade1_heavy_judge as HJ
    import blade2_fint_neural_aligner as FNA

    summary = json.load(open(os.path.join(HERE, "blade2_cpu_results.json"), "r", encoding="utf-8"))
    homo = json.load(open(HJ.HOMO_PATH, "r", encoding="utf-8"))
    seg = HJ.ExactKeySegmenter(homo)
    r2s = HJ.build_rune_to_surfaces(homo)
    judge = HJ.HeavyDualStreamJudge("roberta-large", "gpt2-xl")
    comm = C23.load_commit()

    for row in summary["c23_tierE_f_interrupter_trials"]:
        mt = json.load(open(row["meta_tight_path"], "r", encoding="utf-8"))
        ml = json.load(open(row["meta_loose_path"], "r", encoding="utf-8"))
        if "seed" in row:
            orig_txt, plain, _, _ = C23.dev_tier("E", row["seed"])
            beam_w = 5120
        else:
            orig_txt = open(os.path.join(REPO, "challenges", "c23", "tierE.txt"), "r", encoding="utf-8").read()
            plain = None
            beam_w = 6144

        deint_aligned, final_skips = FNA.align_f_interrupters_neural(orig_txt, mt, ml, judge, seg, homo)
        row["neural_aligned_f_skips"] = len(final_skips)
        fj = B1.run_dual_cpu_lattice(
            row["tag"] + "_phase_locked_b1", deint_aligned, mode="keyskip", beam_wfst=beam_w, omp_b1=8192, omp_b2=2048
        )
        fus = json.load(open(fj, "r", encoding="utf-8"))
        res = HJ.adjudicate_fusion(fus, judge, seg, r2s)

        if plain is not None:
            sc = C23.dev_score(res["final_P"], plain, "E")
            tot_b = sc["blocks_total"]
            row["blade2_16g_final_blocks"] = sc["blocks"]
            row["blade2_16g_final_pct"] = round(100.0 * sc["blocks"] / tot_b, 2)
            row["blade2_16g_pos"] = round(sc["positional"], 5)
            row["blade2_16g_lcs"] = round(sc["lcs"], 5)
            print(
                f"[Blade2-16G dev-E s{row['seed']}] neural_skips={len(final_skips)}/{row['true_interrupters']} -> "
                f"FINAL = {sc['blocks']}/{tot_b} ({row['blade2_16g_final_pct']}%, pos={row['blade2_16g_pos']}, lcs={row['blade2_16g_lcs']})",
                flush=True,
            )
        else:
            tc_E = comm["tiers"]["E"]
            full_E, hit_E, den_E = C23.score(res["final_P"], tc_E, "E")
            row["blade2_16g_final_blocks"] = len(hit_E)
            row["blade2_16g_final_pct"] = round(100.0 * len(hit_E) / den_E, 2)
            row["checker_verdict_exit_code"] = C23.verdict(full_E, len(hit_E), den_E)
            row["private_sha256"] = hashlib.sha256(C23.serialize(res["final_P"]).encode("ascii")).hexdigest()
            print(
                f"[Blade2-16G SEALED Tier-E] neural_skips={len(final_skips)} -> "
                f"FINAL = {len(hit_E)}/{den_E} ({row['blade2_16g_final_pct']}%, exit={row['checker_verdict_exit_code']})",
                flush=True,
            )
        row.pop("meta_tight_path", None)
        row.pop("meta_loose_path", None)

    out_json = os.path.join(HERE, "blade2_results.json")
    json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
    print("BLADE2_ALL_DONE ->", out_json, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-stage", action="store_true")
    ap.add_argument("--gpu-polish", action="store_true")
    a = ap.parse_args()
    if a.cpu_stage:
        stage_cpu_blade2()
    if a.gpu_polish:
        stage_gpu_polish_tierE()
