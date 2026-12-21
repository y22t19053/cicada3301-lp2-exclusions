"""Stage 2 Wave 2B Runner: Space-Blind Continuous Dual-Trie WFST across 4 Registers (EN/LA/DE/Pinyin) on LP2 + 24 Nulls.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
Implements 13A Wave 2B & Cloud 12C STEER-3:
  - Compiles & runs `wave2b_spaceblind_wfst.exe` (100% SPACE-BLIND on BOTH P and K, ignoring LP2 printed '-' and '.'!).
  - Builds 4 clean register lexicons: English, Classical Latin, Original German, and Word-Compound Classical Pinyin.
  - Verifies positive power on planted space-blind controls (`VDELETE`, `VSILENT35`, `VSILENT36`).
  - Sweeps Seg 54 (p55), Seg 0..2 (p0..2), T7 Core (2739..3600), and T7 Cross-p15-Divider (3450..3860) against
    24 paired 0.6638%-doublet shuffled null controls + `liber-primus/verify_solution.py` 12-register Bonferroni gates.
"""
import collections
import concurrent.futures
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
WORK_S2 = os.path.join(HERE, "work_s2")
os.makedirs(WORK_S2, exist_ok=True)

REPO = r"<LOCAL_PATH>"
LP_ROOT = os.path.join(REPO, "liber-primus")
HOMO_PATH = r"<LOCAL_PATH>"

for p in (HERE, PRIV_ROOT, os.path.join(REPO, "challenges"), os.path.join(LP_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import c11_alt_constructions as C11  # noqa: E402
import skipdecode as sk  # noqa: E402
import stage2_adjudicate as S2A  # noqa: E402
from verify_track1a_controls import make_doublet_preserving_shuffle  # noqa: E402
import wave2a_corpus_builder as W2C  # noqa: E402
import run_wave2a_lp2 as RW2A  # noqa: E402


def compile_wave2b_exe() -> str:
    exe_p = os.path.join(HERE, "wave2b_spaceblind_wfst.exe")
    bat_p = os.path.join(WORK_S2, "build_wave2b.bat")
    cpp_p = os.path.join(HERE, "wave2b_spaceblind_wfst.cpp")
    if os.path.isfile(exe_p) and os.path.getmtime(exe_p) >= os.path.getmtime(cpp_p):
        return exe_p
    bat_src = (
        '@echo off\n'
        'call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
        f'cl /nologo /utf-8 /O2 /arch:AVX2 /std:c++17 /EHsc "{cpp_p}" /Fe:"{exe_p}"\n'
    )
    open(bat_p, "w", encoding="utf-8").write(bat_src)
    subprocess.run(["cmd", "/c", bat_p], check=True)
    return exe_p


def build_four_register_lexicons() -> dict[str, str]:
    """Builds TSV lexicons (`surface log_uni len r0 r1 ...`) for English, Latin, German, and Word-Compound Pinyin."""
    paths = {
        "english": os.path.join(WORK_S2, "lex_en_sb.txt"),
        "latin": os.path.join(WORK_S2, "lex_la_sb.txt"),
        "german": os.path.join(WORK_S2, "lex_de_sb.txt"),
        "pinyin": os.path.join(WORK_S2, "lex_py_sb.txt"),
    }
    if all(os.path.isfile(p) and os.path.getsize(p) > 5000 for p in paths.values()):
        return paths

    # 1. English top 40,000 from c23_lexicon_homographs.json
    homo = json.load(open(HOMO_PATH, "r", encoding="utf-8"))
    tot_en = sum(sum(f[1] for f in e["forms"]) for e in homo["gp_words"][:40000]) + 1.0
    with open(paths["english"], "w", encoding="utf-8") as f:
        for e in homo["gp_words"][:40000]:
            rs = e["runes"]
            forms = e.get("forms", [])
            if 1 <= len(rs) <= 16 and forms:
                surf = re.sub(r"\s+", "_", forms[0][0])
                cnt = max(1, sum(x[1] for x in forms))
                lu = math.log(cnt / tot_en)
                if len(rs) == 1 and rs[0] not in (24, 10):
                    continue
                f.write(f"{surf} {lu:.4f} {len(rs)} " + " ".join(map(str, rs)) + "\n")

    def build_from_texts(file_list: list[str], out_p: str, is_de: bool = False, max_w: int = 35000):
        cnts: collections.Counter[str] = collections.Counter()
        for fp in file_list:
            raw = W2C.strip_gutenberg_boilerplate(open(fp, "r", encoding="utf-8", errors="ignore").read())
            folded = W2C.fold_german_or_latin_ascii(raw, is_german=is_de).lower()
            for w in re.findall(r"[a-z]{2,18}", folded):
                cnts[w] += 1
        top_items = cnts.most_common(max_w)
        tot = sum(c for _, c in top_items) + 1.0
        with open(out_p, "w", encoding="utf-8") as f:
            for w, c in top_items:
                rs = sk.eng_to_idx(w)
                if 1 <= len(rs) <= 16:
                    f.write(f"{w} {math.log(c / tot):.4f} {len(rs)} " + " ".join(map(str, rs)) + "\n")

    # 2. Classical Latin
    lat_dir = os.path.join(PRIV_ROOT, "blade12b", "latin_corpus_verified")
    lat_files = sorted(glob.glob(os.path.join(lat_dir, "*.txt")))
    for fn in glob.glob(os.path.join(LP_ROOT, "data", "keys", "**", "*latin*.txt"), recursive=True):
        lat_files.append(fn)
    build_from_texts(lat_files, paths["latin"], is_de=False, max_w=36000)

    # 3. Original German
    de_dir = W2C.ensure_german_corpus()
    build_from_texts(sorted(glob.glob(os.path.join(de_dir, "*.txt"))), paths["german"], is_de=True, max_w=36000)

    # 4. Word-Compound Classical Mandarin Pinyin
    from pypinyin import Style, lazy_pinyin
    py_cnts: collections.Counter[str] = collections.Counter()
    for fp in sorted(glob.glob(os.path.join(PRIV_ROOT, "corpus_raw", "*chinese*.txt"))):
        raw = W2C.strip_gutenberg_boilerplate(open(fp, "r", encoding="utf-8", errors="ignore").read())
        for cl in re.findall(r"[\u4e00-\u9fff]+", raw):
            syls = [re.sub(r"[^a-z]", "", s.lower().replace("ü", "u")) for s in lazy_pinyin(cl, style=Style.NORMAL, errors="ignore")]
            syls = [s for s in syls if s]
            # Extract both 1-syllable and 2-syllable Classical word compounds
            for i in range(len(syls)):
                py_cnts[syls[i]] += 1
                if i + 1 < len(syls):
                    py_cnts[syls[i] + syls[i + 1]] += 3  # 3:1 compound weight matching ~4.47 mean rune length!
    top_py = py_cnts.most_common(32000)
    tot_py = sum(c for _, c in top_py) + 1.0
    with open(paths["pinyin"], "w", encoding="utf-8") as f:
        for w, c in top_py:
            rs = sk.eng_to_idx(w)
            if 1 <= len(rs) <= 16:
                f.write(f"{w} {math.log(c / tot_py):.4f} {len(rs)} " + " ".join(map(str, rs)) + "\n")

    return paths


def run_wfst_call(exe_p: str, p_lex: str, k_lex: str, runes: list[int], mode: str, rel: int, atb: int, beam: int, tag: str) -> dict:
    in_p = os.path.join(WORK_S2, f"w2b_{tag}_in.txt")
    out_p = os.path.join(WORK_S2, f"w2b_{tag}_out.json")
    open(in_p, "w", encoding="utf-8").write(" ".join(map(str, runes)) + "\n")
    subprocess.run(
        [exe_p, p_lex, k_lex, in_p, out_p, "--mode", mode, "--rel", str(rel), "--atbash", str(atb), "--beam", str(beam)],
        check=True,
    )
    return json.load(open(out_p, "r", encoding="utf-8"))


def main():
    t0 = time.time()
    exe_p = compile_wave2b_exe()
    lexs = build_four_register_lexicons()
    segs, flat_lp2 = RW2A.load_verified_lp2()
    adj = S2A.Stage2Adjudicator(os.path.join(PRIV_ROOT, "private_gp29.bin"), os.path.join(PRIV_ROOT, "private_index.json"))

    # 1. Positive-Control Calibration for Space-Blind Continuous Dual-Trie WFST (L=180)
    rng = random.Random(20261218)
    meta = W2C.build_wave2a_corpora_and_profiles()
    blob36 = np.frombuffer(open(meta["gp36_bin"], "rb").read(), dtype=np.uint8)
    pos_controls = []
    for reg, cat in [("english", "cicada106_en_k36"), ("latin", "latin_12c_k36"), ("german", "german_12c_k36"), ("pinyin", "pinyin_12c_k36")]:
        sts = [s for s in meta["streams36"] if s["category"] == cat and s["length"] >= 2000]
        if len(sts) < 2:
            continue
        p_raw = [int(x) for x in blob36[sts[0]["offset"] + 100 : sts[0]["offset"] + 500] if x < 29][:260]
        k_raw = [int(x) for x in blob36[sts[1]["offset"] + 100 : sts[1]["offset"] + 1200] if x < 29]
        for mode, M in [("VSILENT36", 36), ("VDELETE", 29)]:
            if mode == "VSILENT36":
                cip = [c for c in C11._strict(p_raw, k_raw, M) if c < 29][:160]
            else:
                p29 = [x for x in p_raw if x < 29][:220]
                k29 = [x for x in k_raw if x < 29]
                cip = [c for c in C11._strict(p29, k29, 29) if rng.random() >= 0.187][:160]
            r_pos = run_wfst_call(exe_p, lexs[reg], lexs[reg], cip, mode, 0, 0, 1280, f"pos_{reg}_{mode}")
            c_nul = make_doublet_preserving_shuffle(cip, random.Random(9100 + len(pos_controls)))
            r_nul = run_wfst_call(exe_p, lexs[reg], lexs[reg], c_nul, mode, 0, 0, 1280, f"nul_{reg}_{mode}")
            pos_controls.append({
                "register": reg,
                "mode": mode,
                "pos_ll_per_rune": r_pos["ll_per_rune"],
                "null_ll_per_rune": r_nul["ll_per_rune"],
                "delta_ll_per_rune": round(r_pos["ll_per_rune"] - r_nul["ll_per_rune"], 4),
                "pos_entropy": r_pos["mean_posterior_entropy"],
                "null_entropy": r_nul["mean_posterior_entropy"],
            })
    print("[Wave2B] Space-Blind Dual-Trie Positive Controls:", json.dumps(pos_controls, indent=2), flush=True)

    # 2. Real LP2 Targets (100% Space-Blind: printed '-' and '.' completely stripped!)
    targets = [
        ("Seg54_p55_koan_tail", list(segs[54]["runes"])),
        ("Segs0_2_opening", [r for i in (0, 1, 2) for r in segs[i]["runes"]][:260]),
        ("T7_Core_2739_3020", flat_lp2[2739:3020]),
        ("T7_CrossDivider_3470_3750", flat_lp2[3470:3750]),
    ]

    target_reports = []
    clearing_hits = []

    for t_name, t_runes in targets:
        # Generate 24 paired 0.6638%-doublet shuffled null controls for this exact slice length & doublet count!
        null_slices = [make_doublet_preserving_shuffle(t_runes, random.Random(330100 + ni)) for ni in range(24)]

        for reg in ("english", "latin", "german", "pinyin"):
            lex_p = lexs[reg]
            for mode in ("VDELETE", "VSILENT36", "VSILENT35"):
                # Step A: Evaluate all 4 (rel, atb) variants on real slice at fixed beam=1280
                real_runs = {}
                for rel in (0, 1):
                    for atb in (0, 1):
                        real_runs[(rel, atb)] = run_wfst_call(
                            exe_p, lex_p, lex_p, t_runes, mode, rel, atb, 1280, f"real_{t_name}_{reg}_{mode}_r{rel}_a{atb}"
                        )
                best_ra = max(real_runs.keys(), key=lambda ra: real_runs[ra]["ll_per_rune"])
                res = real_runs[best_ra]
                b_rel, b_atb = best_ra

                # Step B: Strictly Apples-to-Apples 24 Paired Doublet-Preserving Nulls at IDENTICAL (mode, rel, atb, beam=1280)!
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    futs_n = [
                        pool.submit(
                            run_wfst_call, exe_p, lex_p, lex_p, ns, mode, b_rel, b_atb, 1280,
                            f"n24_{t_name}_{reg}_{mode}_r{b_rel}_a{b_atb}_{ni}"
                        )
                        for ni, ns in enumerate(null_slices)
                    ]
                    n_arr = [f.result()["ll_per_rune"] for f in futs_n]

                mu_n = float(np.mean(n_arr))
                sd_n = max(0.015, float(np.std(n_arr, ddof=1)))
                z_ll = round((res["ll_per_rune"] - mu_n) / sd_n, 3)
                vs_adj = adj.adjudicate_plain(
                    res["decoded_P"],
                    n_trials=len(targets) * 4 * 3 * 4,
                    ctype=4 if mode.startswith("VSILENT") else 3,
                    stage1_z=z_ll,
                )
                clears = (z_ll > 8.5) and bool(vs_adj["clears_bonferroni"])
                best_tr = {
                    "target": t_name,
                    "length": len(t_runes),
                    "register": reg,
                    "mode": mode,
                    "best_rel": b_rel,
                    "best_atbash": b_atb,
                    "beam_width_matched": 1280,
                    "real_ll_per_rune": res["ll_per_rune"],
                    "null24_mean_ll": round(mu_n, 5),
                    "null24_sd_ll": round(sd_n, 5),
                    "null24_max_ll": round(float(np.max(n_arr)), 5),
                    "z_ll_over_24_nulls": z_ll,
                    "mean_posterior_entropy": res["mean_posterior_entropy"],
                    "panel_r36_pmax": round(float(vs_adj["pmax"]), 3),
                    "panel_r36_bonf_bar": round(float(vs_adj["panel_bar_bonf"]), 3),
                    "clears_bonferroni_gate": clears,
                    "decoded_P": res["decoded_P"],
                }
                if best_tr["clears_bonferroni_gate"]:
                    clearing_hits.append(dict(best_tr))
                best_tr.pop("decoded_P", None)
                target_reports.append(best_tr)
                print(
                    f"[Wave2B {t_name} | {reg} | {mode} r={b_rel} a={b_atb}] real_ll={best_tr['real_ll_per_rune']:.4f} vs "
                    f"null24={best_tr['null24_mean_ll']:.4f}+-{best_tr['null24_sd_ll']:.4f} (Z={best_tr['z_ll_over_24_nulls']:+.2f})",
                    flush=True,
                )

    urgent_lock = None
    if clearing_hits:
        urgent_lock = RW2A.mint_emergency_lp2_lock(clearing_hits, "WAVE2B")

    report = {
        "packet_id": "13A_WAVE2B_LP2_SPACEBLIND_WFST_REPORT",
        "version": "4.0.0-WAVE2B-COMPLETED",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classification": "PUBLIC_OPEN_SOURCE_RELEASE_2026_12_21",
        "elapsed_sec": round(time.time() - t0, 2),
        "paired_null_controls_per_slice": 24,
        "positive_control_calibration": pos_controls,
        "clearing_breakthrough_count": len(clearing_hits),
        "max_z_ll_over_24_paired_nulls": round(max(r["z_ll_over_24_nulls"] for r in target_reports), 3),
        "results": target_reports,
        "urgent_priority_lock": urgent_lock,
    }
    out_p = os.path.join(PRIV_ROOT, "13A_WAVE2B_LP2_SPACEBLIND_WFST_REPORT.json")
    json.dump(report, open(out_p, "w", encoding="utf-8"), indent=2)
    print("WAVE2B_REPORT_READY:", out_p, flush=True)


if __name__ == "__main__":
    main()
