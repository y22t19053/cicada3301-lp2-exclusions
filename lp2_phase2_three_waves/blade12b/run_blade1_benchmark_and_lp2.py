"""Blade-1 Driver: Dual-Engine (`wfst_cpu` + `openmp_gpt2`) Lattice Fusion + Heavy GPU Dual-Stream Judge.

Runs in two clean decoupled stages inside air-gapped `cicada-catcher-phase1-private/blade12b/`:
  --cpu-lattices : 32-core OpenMP Turbo + WFST-6144 Cross-Seeded Lattice Union on:
                   (1) C23 dev seeds (Tier A & B, seeds 7, 11, 19)
                   (2) Private sealed C23 Tier A & Tier B (reserve ammunition, ZERO GitHub touch)
                   (3) Real LP2 Philosophical Sections (Seg 54, Segs 0..2, T7 Segs 11..18) + Paired Shuffled Nulls
  --gpu-judge    : RTX 4060 FP16 Co-Resident `roberta-large` (Masked PLL) + `gpt2-xl` (1.55B Causal) Dual-Stream Judge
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
LATTICE_DIR = os.path.join(HERE, "lattices_b1")
os.makedirs(LATTICE_DIR, exist_ok=True)

REPO = r"<LOCAL_PATH>"
C32_DIR = r"<LOCAL_PATH>"
WFST_DIAG = r"<LOCAL_PATH>"

OMP_EXE = os.path.join(C32_DIR, "c23_turbo_32core.exe")
OMP_MODELS = os.path.join(C32_DIR, "c23_models_en_v5.bin")
WFST_MODELS = os.path.join(WFST_DIAG, "v5_orig.bin")
FUSION_EXE = os.path.join(HERE, "blade1_wfst_fusion.exe")

sys.path.insert(0, os.path.join(REPO, "challenges"))
import _heavy as H  # noqa: E402
import c23_running_key as C23  # noqa: E402
from lp import gematria as gp  # noqa: E402


def parse_cipher_words(text: str):
    C, words = [], []
    cur_start, cur_len, next_ss, cur_ss = 0, 0, 1, 1
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for ch in line:
            if ch in gp.RUNE_TO_IDX:
                if cur_len == 0:
                    cur_start = len(C)
                    cur_ss = next_ss
                C.append(gp.RUNE_TO_IDX[ch])
                cur_len += 1
            elif ch in "-.":
                if cur_len > 0:
                    words.append((cur_start, cur_len, cur_ss))
                    cur_len = 0
                next_ss = 1 if ch == "." else 0
    if cur_len > 0:
        words.append((cur_start, cur_len, cur_ss))
    return C, words


def auto_supp(C: list[int], mode: str) -> float:
    if mode == "none":
        return 0.0
    if mode == "keyskip":
        return float(H.EXACT_SUPP)
    dbl = sum(1 for a, b in zip(C, C[1:]) if a == b) / max(1, len(C) - 1)
    return 0.0 if dbl > 0.020 else float(H.EXACT_SUPP)


def run_dual_cpu_lattice(
    tag: str, cipher_text: str, mode: str = "auto", beam_wfst: int = 6144, omp_b1: int = 16384, omp_b2: int = 4096
) -> str:
    fus_json = os.path.join(LATTICE_DIR, f"{tag}_fusion.json")
    if os.path.isfile(fus_json) and os.path.getsize(fus_json) > 1024:
        print(f"[Blade1-CPU] Cached {tag} -> {fus_json}", flush=True)
        return fus_json

    t0 = time.time()
    C, words = parse_cipher_words(cipher_text)
    supp = auto_supp(C, mode)

    cip_txt = os.path.join(LATTICE_DIR, f"{tag}_cipher.txt")
    omp_in = os.path.join(LATTICE_DIR, f"{tag}_omp.in")
    omp_json = os.path.join(LATTICE_DIR, f"{tag}_omp.json")
    omp_prior = os.path.join(LATTICE_DIR, f"{tag}_omp_prior.txt")

    open(cip_txt, "w", encoding="utf-8").write(cipher_text)
    with open(omp_in, "w", encoding="utf-8") as f:
        f.write(f"{len(C)} {len(words)} {supp:.8f}\n")
        f.write(" ".join(map(str, C)) + "\n")
        for s, L, ss in words:
            f.write(f"{s} {L} {ss}\n")

    subprocess.run([OMP_EXE, OMP_MODELS, omp_in, omp_json, str(omp_b1), str(omp_b2)], check=True)
    od = json.load(open(omp_json, "r", encoding="utf-8"))
    with open(omp_prior, "w", encoding="utf-8") as f:
        f.write(f"{len(C)} {len(words)}\n")
        f.write(" ".join(map(str, od["final_P"])) + "\n")
        f.write(" ".join(map(str, od["stage1_fwd_P"])) + "\n")
        f.write(" ".join(map(str, od["stage1_bwd_P"])) + "\n")
        for sl in od["slots"]:
            alts = sl["alts"][:12]
            f.write(f"{len(alts)}\n")
            for a in alts:
                f.write(f"{float(a['rel']):.4f} " + " ".join(map(str, a["r"])) + "\n")

    subprocess.run(
        [FUSION_EXE, WFST_MODELS, cip_txt, omp_prior, fus_json, "--supp", f"{supp:.7f}", "--beam", str(beam_wfst)],
        check=True,
    )
    print(f"[Blade1-CPU] Built dual lattice {tag} (T={len(C)}, M={len(words)}, supp={supp:.3f}) in {time.time()-t0:.1f}s", flush=True)
    return fus_json


def make_lp2_section_text(segs: list[dict], idx_list: list[int]) -> str:
    blocks = []
    for si in idx_list:
        rt = segs[si]["raw_runic_text"].strip()
        # Ensure segment-final word closes cleanly with a sentence mark '.'
        if not rt.rstrip("/\n ").endswith((".", "-")):
            rt = rt + "."
        blocks.append(rt)
    return "\n%\n".join(blocks) + "\n"


def make_wordlen_doublet_null(cipher_text: str, seed: int) -> str:
    """Word-length & lag-1 doublet-rate matched shuffled null control."""
    C, words = parse_cipher_words(cipher_text)
    rng = random.Random(seed)
    pool = C[:]
    rng.shuffle(pool)
    # Match lag-1 doublet rate of C
    orig_dbl = sum(1 for a, b in zip(C, C[1:]) if a == b)
    for _ in range(len(pool) * 2):
        cur_dbl = sum(1 for a, b in zip(pool, pool[1:]) if a == b)
        if cur_dbl <= orig_dbl:
            break
        for i in range(1, len(pool)):
            if pool[i] == pool[i - 1]:
                j = rng.randrange(len(pool))
                pool[i], pool[j] = pool[j], pool[i]
                break
    out = []
    for wi, (s, L, ss) in enumerate(words):
        per = (wi + 1 == len(words)) or (words[wi + 1][2] == 1)
        out.append("".join(gp.IDX_TO_RUNE[x] for x in pool[s : s + L]) + ("." if per else "-"))
    return "\n".join("".join(out[i : i + 12]) for i in range(0, len(out), 12)) + "\n"


def stage_cpu_lattices():
    manifest = {"dev": [], "sealed": [], "lp2": []}
    # 1. C23 Dev Seeds (Tier A & Tier B, seeds 7, 11, 19)
    for tier in ("A", "B"):
        for seed in (7, 11, 19):
            tag = f"dev_{tier}_s{seed}"
            text, plain, _, _ = C23.dev_tier(tier, seed)
            fj = run_dual_cpu_lattice(tag, text, mode="none" if tier == "A" else "keyskip", beam_wfst=5120)
            manifest["dev"].append({"tag": tag, "tier": tier, "seed": seed, "fusion_json": fj, "truth": plain})

    # 2. Private Sealed C23 Tier A & Tier B (Beam=6144)
    for tier in ("A", "B"):
        tag = f"sealed_tier{tier}"
        text = open(os.path.join(REPO, "challenges", "c23", f"tier{tier}.txt"), "r", encoding="utf-8").read()
        fj = run_dual_cpu_lattice(tag, text, mode="none" if tier == "A" else "keyskip", beam_wfst=6144)
        manifest["sealed"].append({"tag": tag, "tier": tier, "fusion_json": fj})

    # 3. Real LP2 Philosophical Sections + Paired Word-Length/Doublet Shuffled Nulls
    lp2_segs = json.load(open(os.path.join(PRIV_ROOT, "lp2_canonical_segments.json"), "r", encoding="utf-8"))["segments"]
    lp2_targets = [
        ("lp2_seg54_koan_tail", [54], "keyskip"),
        ("lp2_segs0_2_opening", [0, 1, 2], "keyskip"),
        ("lp2_t7_segs11_14", [11, 12, 13, 14], "none"),
    ]
    for name, idxs, mode in lp2_targets:
        real_txt = make_lp2_section_text(lp2_segs, idxs)
        fj_real = run_dual_cpu_lattice(name, real_txt, mode=mode, beam_wfst=4096)
        null_txt = make_wordlen_doublet_null(real_txt, seed=20261216 + idxs[0])
        fj_null = run_dual_cpu_lattice(name + "_null", null_txt, mode=mode, beam_wfst=4096)
        manifest["lp2"].append({"name": name, "segments": idxs, "mode": mode, "real_json": fj_real, "null_json": fj_null})

    json.dump(manifest, open(os.path.join(LATTICE_DIR, "blade1_manifest.json"), "w", encoding="utf-8"), indent=2)
    print("BLADE1_CPU_LATTICES_DONE", flush=True)


def stage_gpu_judge():
    import blade1_heavy_judge as HJ

    homo = json.load(open(HJ.HOMO_PATH, "r", encoding="utf-8"))
    seg = HJ.ExactKeySegmenter(homo)
    r2s = HJ.build_rune_to_surfaces(homo)
    judge = HJ.HeavyDualStreamJudge("roberta-large", "gpt2-xl")

    manifest = json.load(open(os.path.join(LATTICE_DIR, "blade1_manifest.json"), "r", encoding="utf-8"))
    comm = C23.load_commit()
    report = {"dev_results": [], "sealed_private_reserve": [], "lp2_archaic_judge": []}

    for item in manifest["dev"]:
        fus = json.load(open(item["fusion_json"], "r", encoding="utf-8"))
        truth = item["truth"]
        tier = item["tier"]
        s_omp = C23.dev_score(fus["P_openmp"], truth, tier)
        s_wfs = C23.dev_score(fus["P_base"], truth, tier)
        res = HJ.adjudicate_fusion(fus, judge, seg, r2s)
        s_fin = C23.dev_score(res["final_P"], truth, tier)
        tot_b = s_fin["blocks_total"]
        row = {
            "tag": item["tag"],
            "tier": tier,
            "seed": item["seed"],
            "blocks_total": tot_b,
            "openmp_only_blocks": s_omp["blocks"],
            "openmp_only_pct": round(100.0 * s_omp["blocks"] / tot_b, 2),
            "wfst_fusion_cpu_blocks": s_wfs["blocks"],
            "wfst_fusion_cpu_pct": round(100.0 * s_wfs["blocks"] / tot_b, 2),
            "blade1_final_blocks": s_fin["blocks"],
            "blade1_final_pct": round(100.0 * s_fin["blocks"] / tot_b, 2),
            "blade1_rune_acc": round(s_fin["positional"], 5),
            "island_flips": res["island_flips"],
            "slot_flips": res["slot_flips"],
            "gpt2xl_dual_per_rune": res["gpt2xl_dual_per_rune"],
            "judge_sec": res["judge_sec"],
        }
        print(
            f"[Blade1-Dev {item['tag']}] OpenMP={row['openmp_only_blocks']}/{tot_b} ({row['openmp_only_pct']}%) -> "
            f"DualCPU={row['wfst_fusion_cpu_blocks']}/{tot_b} ({row['wfst_fusion_cpu_pct']}%) -> "
            f"Blade1-16G={row['blade1_final_blocks']}/{tot_b} ({row['blade1_final_pct']}%, rune={row['blade1_rune_acc']:.4f})",
            flush=True,
        )
        report["dev_results"].append(row)

    for item in manifest["sealed"]:
        fus = json.load(open(item["fusion_json"], "r", encoding="utf-8"))
        tier = item["tier"]
        tc = comm["tiers"][tier]
        _, hit_omp, den = C23.score(fus["P_openmp"], tc, tier)
        _, hit_wfs, _ = C23.score(fus["P_base"], tc, tier)
        res = HJ.adjudicate_fusion(fus, judge, seg, r2s)
        full_ok, hit_fin, _ = C23.score(res["final_P"], tc, tier)
        # Union ceiling check across {openmp, wfst_base, blade1_final}
        union_set = set(hit_omp) | set(hit_wfs) | set(hit_fin)
        out_txt = os.path.join(LATTICE_DIR, f"private_blade1_sealed_tier{tier}.txt")
        open(out_txt, "w", encoding="utf-8").write(res["plaintext_runes_formatted"])
        p_sha = hashlib.sha256(C23.serialize(res["final_P"]).encode("ascii")).hexdigest()
        row = {
            "tier": tier,
            "denom_blocks": den,
            "openmp_only_blocks": len(hit_omp),
            "openmp_only_pct": round(100.0 * len(hit_omp) / den, 2),
            "wfst_fusion_cpu_blocks": len(hit_wfs),
            "wfst_fusion_cpu_pct": round(100.0 * len(hit_wfs) / den, 2),
            "blade1_final_blocks": len(hit_fin),
            "blade1_final_pct": round(100.0 * len(hit_fin) / den, 2),
            "three_way_block_union": len(union_set),
            "three_way_union_pct": round(100.0 * len(union_set) / den, 2),
            "checker_verdict_exit_code": C23.verdict(full_ok, len(hit_fin), den),
            "private_reading_sha256": p_sha,
            "island_flips": res["island_flips"],
            "slot_flips": res["slot_flips"],
            "gpt2xl_dual_per_rune": res["gpt2xl_dual_per_rune"],
            "sample_opening_words": " ".join(res["final_words"][:28]),
        }
        print(
            f"[Blade1-SEALED Tier-{tier}] OpenMP={len(hit_omp)}/{den} ({row['openmp_only_pct']}%) -> "
            f"DualCPU={len(hit_wfs)}/{den} ({row['wfst_fusion_cpu_pct']}%) -> "
            f"Blade1-16G={len(hit_fin)}/{den} ({row['blade1_final_pct']}%, union={len(union_set)}/{den}={row['three_way_union_pct']}%)",
            flush=True,
        )
        report["sealed_private_reserve"].append(row)

    for item in manifest["lp2"]:
        fus_r = json.load(open(item["real_json"], "r", encoding="utf-8"))
        fus_n = json.load(open(item["null_json"], "r", encoding="utf-8"))
        res_r = HJ.adjudicate_fusion(fus_r, judge, seg, r2s)
        res_n = HJ.adjudicate_fusion(fus_n, judge, seg, r2s)
        row = {
            "name": item["name"],
            "segments": item["segments"],
            "runes": len(fus_r["C"]),
            "real_gpt2xl_p_per_rune": res_r["gpt2xl_p_per_rune"],
            "real_gpt2xl_k_per_rune": res_r["gpt2xl_k_per_rune"],
            "real_gpt2xl_dual_per_rune": res_r["gpt2xl_dual_per_rune"],
            "null_gpt2xl_dual_per_rune": res_n["gpt2xl_dual_per_rune"],
            "delta_over_null_per_rune": round(res_r["gpt2xl_dual_per_rune"] - res_n["gpt2xl_dual_per_rune"], 5),
            "exceeds_archaic_english_gate": bool(res_r["gpt2xl_dual_per_rune"] > res_n["gpt2xl_dual_per_rune"] + 0.45),
            "real_best_words_preview": " ".join(res_r["final_words"][:24]),
        }
        print(
            f"[Blade1-LP2 {item['name']}] real_dual={row['real_gpt2xl_dual_per_rune']} vs "
            f"null_dual={row['null_gpt2xl_dual_per_rune']} (delta={row['delta_over_null_per_rune']:+.4f})",
            flush=True,
        )
        report["lp2_archaic_judge"].append(row)

    out_p = os.path.join(HERE, "blade1_results.json")
    json.dump(report, open(out_p, "w", encoding="utf-8"), indent=2)
    print("BLADE1_GPU_JUDGE_ALL_DONE ->", out_p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-lattices", action="store_true")
    ap.add_argument("--gpu-judge", action="store_true")
    args = ap.parse_args()
    if args.cpu_lattices:
        stage_cpu_lattices()
    if args.gpu_judge:
        stage_gpu_judge()
