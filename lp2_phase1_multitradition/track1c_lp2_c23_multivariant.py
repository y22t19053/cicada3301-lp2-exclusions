"""Track 1C — Extended Multi-Variant C23 (32-Core C++17 + RTX 4060 GPT-2 Medium) Blind Run on Real LP2.

Supports two-phase hardware-isolated execution so 32-core CPU C++17 decodes run at 100% throughput
with 0 MB GPU VRAM while RTX 4060 runs Track 1B, followed by a 4-second batch GPT-2 Medium GPU pass:
  - `--cpu-stage`: runs positive control + all 3 LP2 sections & paired word-length+doublet-preserving
                   null controls through `c23_turbo_lp2.exe` + 22-letter `ExactKeySegmenter` (0 GPU VRAM).
  - `--gpu-score`: loads `track1c_cpu_stage.json` and batch-scores all recovered `(P, K)` streams with
                   offline `gpt2-medium` on RTX 4060 CUDA, writing `track1c_c23_lp2_results.json`.
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

PRIV = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.abspath(os.path.join(PRIV, ".."))
REPO = os.path.join(SCRATCH, "liber-primus-war-room", "cicada3301")
C23_REF = os.path.join(SCRATCH, "liber-primus-war-room", "c23_32core")
EXE_EXT = os.path.join(PRIV, "c23_lp2_ext", "c23_turbo_lp2.exe")
MODELS_BIN = os.path.join(C23_REF, "c23_models_en_v5.bin")
HOMO_JSON = os.path.join(C23_REF, "c23_lexicon_homographs.json")

for p in (
    PRIV,
    C23_REF,
    os.path.join(REPO, "challenges"),
    os.path.join(REPO, "liber-primus", "src"),
    os.path.join(REPO, "liber-primus", "analysis", "campaign18_skip"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import _heavy as H  # noqa: E402
from lp import gematria as gp  # noqa: E402

REL_LABELS = {0: "ADD(C=P+K)", 1: "SUB(C=P-K)", 2: "KSUB(C=K-P)"}
GP_TOKENS = [
    "F", "U", "TH", "O", "R", "C", "G", "W", "H", "N",
    "I", "J", "EO", "P", "X", "S", "T", "B", "E", "M",
    "L", "NG", "OE", "D", "A", "AE", "Y", "IA", "EA",
]
F22_MAP = str.maketrans({"J": "I", "K": "C", "Q": "C", "V": "U", "Z": "S"})


class PureCPUKeySegmenter:
    """Exact 1D Viterbi 22-letter English word segmenter (zero torch import so --cpu-stage uses 0 GPU)."""

    def __init__(self, homo_data: dict):
        self.f22_surface: dict[str, str] = {}
        self.f22_logp: dict[str, float] = {}
        tot = 0.0
        counts: dict[str, int] = {}
        for w22, forms in homo_data["f22_words"].items():
            c = sum(x[1] for x in forms)
            counts[w22] = c
            tot += c + 0.5
            self.f22_surface[w22] = forms[0][0]
        for w22, c in counts.items():
            self.f22_logp[w22] = math.log((c + 0.5) / tot)
        self.max_wlen = 20

    def segment_22(self, s22: str) -> tuple[list[str], float]:
        n = len(s22)
        if n == 0:
            return [], 0.0
        dp = [-1e30] * (n + 1)
        back = [0] * (n + 1)
        tok_out = [""] * (n + 1)
        dp[0] = 0.0
        f22_lp = self.f22_logp
        f22_surf = self.f22_surface
        mwl = self.max_wlen

        for i in range(1, n + 1):
            best_v = -1e30
            best_j = i - 1
            best_w = s22[i - 1 : i].lower()
            lo = max(0, i - mwl)
            for j in range(lo, i):
                sub = s22[j:i]
                wlp = f22_lp.get(sub)
                if wlp is not None:
                    v = dp[j] + wlp
                    if v > best_v:
                        best_v = v
                        best_j = j
                        best_w = f22_surf[sub]
                else:
                    L = i - j
                    if L <= 8:
                        v = dp[j] - (8.5 + 4.1 * L)
                        if v > best_v:
                            best_v = v
                            best_j = j
                            best_w = sub.lower()
            dp[i] = best_v
            back[i] = best_j
            tok_out[i] = best_w

        words = []
        cur = n
        while cur > 0:
            words.append(tok_out[cur])
            cur = back[cur]
        words.reverse()
        return words, dp[n]


def parse_lp2_runic_section(raw_texts: list[str], strip_interior_f: bool = False):
    C, words, cur_runes = [], [], []
    next_ss = 1
    cur_ss = 1

    def flush_word(is_period: bool):
        nonlocal cur_runes, next_ss, cur_ss
        if cur_runes:
            w = cur_runes
            if strip_interior_f and len(w) > 1:
                w2 = [r for r in w if r != 0]
                if w2:
                    w = w2
            s = len(C)
            C.extend(w)
            words.append((s, len(w), cur_ss))
            cur_runes = []
        next_ss = 1 if is_period else 0

    for page_txt in raw_texts:
        for ch in page_txt:
            if ch in gp.RUNE_TO_IDX:
                if not cur_runes:
                    cur_ss = next_ss
                cur_runes.append(gp.RUNE_TO_IDX[ch])
            elif ch == "-":
                flush_word(False)
            elif ch in ".&$%:;!?":
                flush_word(True)
        flush_word(True)

    assert sum(w[1] for w in words) == len(C)
    return C, words


def make_wordlen_doublet_preserving_null(C: list[int], words: list[tuple[int, int, int]], seed: int):
    rng = random.Random(seed)
    target_d = sum(1 for i in range(len(C) - 1) if C[i] == C[i + 1])
    arr = list(C)
    for _ in range(12):
        rng.shuffle(arr)
        for _ in range(800):
            cur_d = sum(1 for i in range(len(arr) - 1) if arr[i] == arr[i + 1])
            if cur_d == target_d:
                return arr, words
            i = rng.randrange(1, len(arr) - 1)
            k = rng.randrange(1, len(arr) - 1)
            old_loc = (arr[i] == arr[i - 1]) + (arr[i] == arr[i + 1]) + (arr[k] == arr[k - 1]) + (arr[k] == arr[k + 1])
            arr[i], arr[k] = arr[k], arr[i]
            new_loc = (arr[i] == arr[i - 1]) + (arr[i] == arr[i + 1]) + (arr[k] == arr[k - 1]) + (arr[k] == arr[k + 1])
            if (cur_d < target_d and new_loc <= old_loc) or (cur_d > target_d and new_loc >= old_loc):
                arr[i], arr[k] = arr[k], arr[i]
    return arr, words


def extract_key_stream(C_raw: list[int], P: list[int], rel_mode: int, atbash: int, f_arc: int) -> list[int]:
    K = []
    for cr, pt in zip(C_raw, P):
        if f_arc and cr == 0 and pt == 0:
            continue
        ct = (28 - cr) if atbash else cr
        if rel_mode == 0:
            ku = (ct + 29 - pt) % 29
        elif rel_mode == 1:
            ku = (pt + 29 - ct) % 29
        else:
            ku = (ct + pt) % 29
        K.append(ku)
    return K


def render_plain_words(res: dict, P: list[int], words: list[tuple[int, int, int]], gp_id_to_surface: dict[int, str]) -> str:
    slots = res.get("slots", [])
    out = []
    for idx, (s, L, ss) in enumerate(words):
        surf = gp_id_to_surface.get(int(slots[idx]["chosen_wid"])) if idx < len(slots) else None
        if not surf:
            surf = "".join(GP_TOKENS[P[s + j]] for j in range(L)).lower()
        if ss and surf:
            surf = surf[0].upper() + surf[1:]
        out.append(surf)
    return " ".join(out)


def run_c23_ext(C: list[int], words: list[tuple[int, int, int]], supp: float,
                rel_mode: int, atbash: int, f_arc: int, char_beam: int, word_beam: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="c23lp2_") as td:
        in_p = os.path.join(td, "cipher.in")
        out_p = os.path.join(td, "out.json")
        with open(in_p, "w", encoding="utf-8") as f:
            f.write(f"{len(C)} {len(words)} {supp:.8f}\n")
            f.write(" ".join(map(str, C)) + "\n")
            for s, L, ss in words:
                f.write(f"{s} {L} {ss}\n")
        t0 = time.time()
        proc = subprocess.run(
            [EXE_EXT, MODELS_BIN, in_p, out_p, str(char_beam), str(word_beam),
             str(rel_mode), str(atbash), str(f_arc)],
            capture_output=True, text=True, check=True,
        )
        res = json.load(open(out_p, "r", encoding="utf-8"))
        res["wall_sec"] = round(time.time() - t0, 2)
        return res


def verify_c23_multivariant_positive_control(key_seg: PureCPUKeySegmenter, homo_surface: dict) -> dict:
    import skipdecode as sk
    p_words_str = (
        "FIND THE SACRED TRUTH WITHIN YOUR OWN REASON FOR WISDOM GROWS FROM PATIENT STUDY "
        "AND CAREFUL PROOF BEYOND ALL BLIND BELIEF AND FEAR"
    ).split()
    k_str = (
        "WHEN IN THE COURSE OF HUMAN EVENTS IT BECOMES NECESSARY FOR ONE PEOPLE TO DISSOLVE "
        "THE POLITICAL BANDS WHICH HAVE CONNECTED THEM WITH ANOTHER AND TO ASSUME AMONG THE POWERS"
    )
    K_runes = sk.eng_to_idx(k_str)
    C_raw, truth_P, words = [], [], []
    j = 0
    prev_raw_c = None
    rng = random.Random(330188)
    for wi, w in enumerate(p_words_str):
        wr = sk.eng_to_idx(w)
        s = len(C_raw)
        for p in wr:
            truth_P.append(p)
            if p == 0:
                C_raw.append(0)
                continue
            while True:
                c_no_atb = (p - K_runes[j] + 29) % 29
                if prev_raw_c is not None and c_no_atb == prev_raw_c and rng.random() < float(H.EXACT_SUPP):
                    j += 1
                    continue
                break
            prev_raw_c = c_no_atb
            C_raw.append(28 - c_no_atb)
            j += 1
        words.append((s, len(wr), 1 if wi == 0 else 0))

    res = run_c23_ext(C_raw, words, float(H.EXACT_SUPP), rel_mode=1, atbash=1, f_arc=1, char_beam=8192, word_beam=2048)
    pred_P = res["final_P"]
    exact_pos = sum(a == b for a, b in zip(pred_P, truth_P)) / len(truth_P)
    K_ext = extract_key_stream(C_raw, pred_P, 1, 1, 1)
    s22 = "".join(GP_TOKENS[x] for x in K_ext).translate(F22_MAP)
    k_words, k_lp = key_seg.segment_22(s22)
    p_text = render_plain_words(res, pred_P, words, homo_surface)
    print(f"[TRACK-1C-POSCTRL] REL_SUB+Atbash+F_arc L={len(C_raw)} exact_rune_acc={exact_pos:.3f} "
          f"joint/rune={res['joint_score_per_rune']:.3f}", flush=True)
    assert exact_pos >= 0.70, f"Track 1C positive control failed: exact_pos={exact_pos}"
    return {
        "variant_tested": "REL_SUB(C=P-K) + Atbash(28-C) + LP1_F_bypass",
        "L": len(C_raw),
        "exact_positional_rune_accuracy": round(exact_pos, 4),
        "joint_score_per_rune": round(res["joint_score_per_rune"], 4),
        "key_wordseg_lp_per_letter": round(k_lp / max(1, len(s22)), 4),
        "recovered_P_head": p_text[:140],
        "recovered_K_head": " ".join(k_words)[:140],
        "passed": True,
    }


def eval_cpu_row(res: dict, C_raw: list[int], words: list[tuple[int, int, int]],
                 rel_mode: int, atbash: int, f_arc: int,
                 key_seg: PureCPUKeySegmenter, homo_surface: dict) -> dict:
    P = res["final_P"]
    K = extract_key_stream(C_raw, P, rel_mode, atbash, f_arc)
    s22 = "".join(GP_TOKENS[x] for x in K).translate(F22_MAP)
    k_words, k_seg_lp = key_seg.segment_22(s22)
    k_text = " ".join(k_words)
    p_text = render_plain_words(res, P, words, homo_surface)

    margins = []
    for sl in res.get("slots", []):
        alts = sl.get("alts", [])
        if len(alts) >= 2:
            margins.append(float(alts[0]["rel"]) - float(alts[1]["rel"]))
    mean_margin = float(sum(margins) / len(margins)) if margins else 0.0

    return {
        "rel_mode": rel_mode,
        "relation": REL_LABELS[rel_mode],
        "atbash": bool(atbash),
        "f_arc": bool(f_arc),
        "T": len(C_raw),
        "n_words": len(words),
        "wall_sec": res["wall_sec"],
        "joint_score_per_rune": round(float(res["joint_score_per_rune"]), 4),
        "slot_margin_mean": round(mean_margin, 4),
        "key_wordseg_lp_per_letter": round(float(k_seg_lp) / max(1, len(s22)), 4),
        "full_P": p_text,
        "full_K": k_text,
        "sample_P": p_text[:180],
        "sample_K": k_text[:180],
    }


def run_cpu_stage():
    t0 = time.time()
    homo_data = json.load(open(HOMO_JSON, "r", encoding="utf-8"))
    homo_surface = {int(entry["id"]): entry["forms"][0][0] for entry in homo_data.get("gp_words", []) if entry.get("forms")}
    key_seg = PureCPUKeySegmenter(homo_data)

    pos_ctrl = verify_c23_multivariant_positive_control(key_seg, homo_surface)
    lp2_segs = json.load(open(os.path.join(PRIV, "lp2_canonical_segments.json"), encoding="utf-8"))["segments"]

    sections = [
        ("Seg_54_Pre_AN_END", [lp2_segs[54]["raw_runic_text"]], 8192, 2048),
        ("Seg_0_to_2_Opening", [lp2_segs[i]["raw_runic_text"] for i in (0, 1, 2)], 6144, 1536),
        ("T7_Anomaly_Segs_11_to_18", [lp2_segs[i]["raw_runic_text"] for i in range(11, 19)], 4096, 1024),
    ]
    variants = [(rel, atb, farc) for rel in (0, 1, 2) for atb in (0, 1) for farc in (0, 1)]
    sec_out = []

    for sec_idx, (sec_name, raw_pages, cb_w, wb_w) in enumerate(sections):
        C_real, W_real = parse_lp2_runic_section(raw_pages, strip_interior_f=False)
        supp = float(H.EXACT_SUPP)
        print(f"\n[TRACK-1C-CPU] {sec_name}: T={len(C_real)} runes, NW={len(W_real)} words", flush=True)

        null_variants = variants if len(C_real) <= 120 else [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 1)]
        null_rows = []
        for nvi, (rel, atb, farc) in enumerate(null_variants):
            C_null, W_null = make_wordlen_doublet_preserving_null(C_real, W_real, seed=330200 + sec_idx * 100 + nvi)
            r_n = run_c23_ext(C_null, W_null, supp, rel, atb, farc, cb_w, wb_w)
            null_rows.append(eval_cpu_row(r_n, C_null, W_null, rel, atb, farc, key_seg, homo_surface))

        real_rows = []
        for (rel, atb, farc) in variants:
            r_r = run_c23_ext(C_real, W_real, supp, rel, atb, farc, cb_w, wb_w)
            ev_r = eval_cpu_row(r_r, C_real, W_real, rel, atb, farc, key_seg, homo_surface)
            real_rows.append(ev_r)
            print(
                f"  [CPU-REAL] {sec_name:24s} rel={rel} atb={atb} farc={farc} | "
                f"joint={ev_r['joint_score_per_rune']:6.3f} kseg={ev_r['key_wordseg_lp_per_letter']:6.3f} ({ev_r['wall_sec']:.1f}s)",
                flush=True,
            )

        if len(C_real) <= 800:
            C_fs, W_fs = parse_lp2_runic_section(raw_pages, strip_interior_f=True)
            for rel in (0, 1):
                r_fs = run_c23_ext(C_fs, W_fs, supp, rel, 0, 0, cb_w, wb_w)
                ev_fs = eval_cpu_row(r_fs, C_fs, W_fs, rel, 0, 0, key_seg, homo_surface)
                ev_fs["variant_note"] = "interior_F_null_stripped"
                real_rows.append(ev_fs)

        sec_out.append({
            "section": sec_name,
            "T_runes": len(C_real),
            "n_printed_words": len(W_real),
            "real_rows": real_rows,
            "null_rows": null_rows,
        })

    stage_p = os.path.join(PRIV, "track1c_cpu_stage.json")
    with open(stage_p, "w", encoding="utf-8") as f:
        json.dump({"cpu_elapsed_sec": round(time.time() - t0, 2), "positive_control": pos_ctrl, "sections": sec_out}, f, indent=2)
    print(f"\n[TRACK-1C-CPU-DONE] Saved {stage_p} ({time.time() - t0:.1f}s)", flush=True)


def run_gpu_score():
    import c23_neural_polish_gpu as NGPU
    t0 = time.time()
    stage = json.load(open(os.path.join(PRIV, "track1c_cpu_stage.json"), encoding="utf-8"))
    gpt2 = NGPU.NeuralDualScorer("gpt2-medium")

    def score_full_text(txt: str) -> float:
        ws = txt.split()
        if not ws:
            return 0.0
        chunks = [" ".join(ws[i : i + 150]) for i in range(0, len(ws), 150)]
        return float(sum(gpt2.score_texts(chunks)))

    section_reports = []
    for sec in stage["sections"]:
        for row in sec["real_rows"] + sec["null_rows"]:
            T = max(1, int(row["T"]))
            lp_p = score_full_text(row.pop("full_P"))
            lp_k = score_full_text(row.pop("full_K"))
            row["gpt2_plain_lp_per_rune"] = round(lp_p / T, 4)
            row["gpt2_key_lp_per_rune"] = round(lp_k / T, 4)
            row["gpt2_dual_lp_per_rune"] = round((lp_p + lp_k) / T, 4)

        def stat_summary(rows, key):
            vals = [x[key] for x in rows]
            m = sum(vals) / len(vals)
            sd = max(1e-4, math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)))
            return {"mean": round(m, 4), "sd": round(sd, 4), "max": round(max(vals), 4), "min": round(min(vals), 4)}

        null_rows = sec["null_rows"]
        real_rows = sec["real_rows"]
        null_joint = stat_summary(null_rows, "joint_score_per_rune")
        null_kseg = stat_summary(null_rows, "key_wordseg_lp_per_letter")
        null_gpt2 = stat_summary(null_rows, "gpt2_dual_lp_per_rune")

        best_joint = max(real_rows, key=lambda x: x["joint_score_per_rune"])
        best_gpt2 = max(real_rows, key=lambda x: x["gpt2_dual_lp_per_rune"])
        z_joint = (best_joint["joint_score_per_rune"] - null_joint["mean"]) / null_joint["sd"]
        z_gpt2 = (best_gpt2["gpt2_dual_lp_per_rune"] - null_gpt2["mean"]) / null_gpt2["sd"]
        clears = (z_joint >= 4.5) and (z_gpt2 >= 4.5)

        section_reports.append({
            "section": sec["section"],
            "T_runes": sec["T_runes"],
            "n_printed_words": sec["n_printed_words"],
            "n_real_variants_tested": len(real_rows),
            "n_paired_null_controls": len(null_rows),
            "null_envelope": {
                "joint_score_per_rune": null_joint,
                "key_wordseg_lp_per_letter": null_kseg,
                "gpt2_dual_lp_per_rune": null_gpt2,
            },
            "real_best_by_joint": best_joint,
            "real_best_by_gpt2": best_gpt2,
            "z_over_paired_null_joint": round(z_joint, 3),
            "z_over_paired_null_gpt2": round(z_gpt2, 3),
            "exceeds_null_envelope": bool(clears),
            "all_real_variants": real_rows,
            "all_null_controls": null_rows,
        })
        print(
            f"[TRACK-1C-SEC-DONE] {sec['section']}: best_joint={best_joint['joint_score_per_rune']:.3f} "
            f"(null max={null_joint['max']:.3f}, z={z_joint:+.2f}) | "
            f"best_gpt2={best_gpt2['gpt2_dual_lp_per_rune']:.3f} (null max={null_gpt2['max']:.3f}, z={z_gpt2:+.2f}) | "
            f"exceeds_null={clears}",
            flush=True,
        )

    any_hit = any(s["exceeds_null_envelope"] for s in section_reports)
    out_doc = {
        "track": "1C_MULTI_VARIANT_C23_TEXT_AGNOSTIC_LP2_BLIND_ATTACK",
        "elapsed_sec": round(stage["cpu_elapsed_sec"] + (time.time() - t0), 2),
        "positive_control": stage["positive_control"],
        "verdict": "FLAGGED_ANOMALY_OVER_WORDLEN_NULL" if any_hit else "CLEAN_NEGATIVE_INDISTINGUISHABLE_FROM_WORDLEN_DOUBLET_NULL",
        "sections": section_reports,
    }
    out_p = os.path.join(PRIV, "track1c_c23_lp2_results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2, ensure_ascii=False)
    print(f"\n[TRACK-1C-COMPLETE] Verdict={out_doc['verdict']} | Total Elapsed={out_doc['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    if "--cpu-stage" in sys.argv:
        run_cpu_stage()
    elif "--gpu-score" in sys.argv:
        run_gpu_score()
    else:
        run_cpu_stage()
        run_gpu_score()
