"""Blade-1 Heavy Dual-Stream Neural Judge (`roberta-large` Masked PLL + `gpt2-xl` 1.55B Causal Dual-Stream).

Strictly Air-Gapped inside `cicada-catcher-phase1-private/blade12b/`.
Co-mounts frozen public `roberta-large` (FP16, ~0.66 GB) + `gpt2-xl` (FP16, ~3.10 GB) inside RTX 4060 GDDR6 VRAM
at `batch_size=128`, adjudicating multi-word disagreement islands and close single-slot ties from the fused
`wfst_cpu` + `openmp_gpt2` lattice on BOTH Plaintext P and De-Skipped Key K.
"""
import json
import math
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

HOMO_PATH = r"<LOCAL_PATH>"

GP_TOKENS = [
    "F", "U", "TH", "O", "R", "C", "G", "W", "H", "N",
    "I", "J", "EO", "P", "X", "S", "T", "B", "E", "M",
    "L", "NG", "OE", "D", "A", "AE", "Y", "IA", "EA",
]
GP_RUNES = [
    "ᚠ", "ᚢ", "ᚦ", "ᚩ", "ᚱ", "ᚳ", "ᚷ", "ᚹ", "ᚻ", "ᚾ",
    "ᛁ", "ᛄ", "ᛇ", "ᛈ", "ᛉ", "ᛋ", "ᛏ", "ᛒ", "ᛖ", "ᛗ",
    "ᛚ", "ᛝ", "ᛟ", "ᛞ", "ᚪ", "ᚫ", "ᚣ", "ᛡ", "ᛠ",
]


class ExactKeySegmenter:
    """Exact 1D Viterbi 22-letter word segmenter + keyskip clash recovery + affected-span locator."""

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

    def segment_22_with_spans(self, s22: str) -> tuple[list[str], list[tuple[int, int]], float]:
        n = len(s22)
        if n == 0:
            return [], [], 0.0
        dp = [-1e30] * (n + 1)
        back = [0] * (n + 1)
        tok_out = [""] * (n + 1)
        dp[0] = 0.0
        f22_lp, f22_surf, mwl = self.f22_logp, self.f22_surface, self.max_wlen
        for i in range(1, n + 1):
            best_v, best_j, best_w = -1e30, i - 1, s22[i - 1 : i].lower()
            lo = max(0, i - mwl)
            for j in range(lo, i):
                sub = s22[j:i]
                wlp = f22_lp.get(sub)
                if wlp is not None:
                    v = dp[j] + wlp
                    if v > best_v:
                        best_v, best_j, best_w = v, j, f22_surf[sub]
                else:
                    L = i - j
                    if L <= 8:
                        v = dp[j] - (8.5 + 4.1 * L)
                        if v > best_v:
                            best_v, best_j, best_w = v, j, sub.lower()
            dp[i], back[i], tok_out[i] = best_v, best_j, best_w
        words, spans = [], []
        cur = n
        while cur > 0:
            prv = back[cur]
            words.append(tok_out[cur])
            spans.append((prv, cur))
            cur = prv
        words.reverse()
        spans.reverse()
        return words, spans, dp[n]

    def reconstruct_key_parts(
        self, C: list[int], P: list[int], t0: int, t1: int, focus_s: int, focus_e: int, supp: float
    ) -> tuple[str, str, str, str, float]:
        """Returns (full_k_str, left_k_str, mid_k_str, right_k_str, norm_seg_score)."""
        use_skip = supp > 1e-6
        log_supp = math.log(supp) if use_skip else -1e9
        log_keep = math.log(1.0 - supp) if use_skip else 0.0

        chunks, clashes, extras = [], [], []
        for t in range(t0, t1):
            ct, pt = C[t], P[t]
            chunks.append(GP_TOKENS[(ct - pt) % 29])
            if use_skip and t > 0:
                clashes.append(GP_TOKENS[(C[t - 1] - pt) % 29])
                extras.append(log_keep if ct == C[t - 1] else 0.0)
            else:
                clashes.append("")
                extras.append(0.0)

        chosen = chunks[:]
        skip_bonus = sum(extras)
        if use_skip:
            n_c = len(chunks)
            for idx in range(n_c):
                cl = clashes[idx]
                if not cl:
                    continue
                w_lo, w_hi = max(0, idx - 8), min(n_c, idx + 9)
                _, _, sc_no = self.segment_22_with_spans("".join(chosen[w_lo:w_hi]))
                _, _, sc_yes = self.segment_22_with_spans(
                    "".join(chosen[w_lo:idx]) + cl + "".join(chosen[idx:w_hi])
                )
                if (sc_yes + log_supp + 1.68 * len(cl)) > sc_no + 1.20:
                    chosen[idx] = cl + chosen[idx]
                    skip_bonus += log_supp

        # Track character offset range corresponding to cipher positions [focus_s, focus_e]
        ch_pos = 0
        c_foc_lo, c_foc_hi = 0, 0
        rel_s = max(0, focus_s - t0)
        rel_e = min(len(chosen), max(rel_s + 1, focus_e - t0 + (1 if use_skip else 0)))
        for idx, tok in enumerate(chosen):
            if idx == rel_s:
                c_foc_lo = ch_pos
            ch_pos += len(tok)
            if idx + 1 == rel_e:
                c_foc_hi = ch_pos
        if c_foc_hi <= c_foc_lo:
            c_foc_hi = min(ch_pos, c_foc_lo + 2)

        s_full = "".join(chosen)
        ws, spans, sc_full = self.segment_22_with_spans(s_full)
        norm_sc = sc_full + 1.72 * (len(s_full) - sum(len(x) for x in chunks)) + skip_bonus
        if not ws:
            return "", "", "", "", norm_sc

        w_lo_idx, w_hi_idx = len(ws), 0
        for wi, ( c0, c1 ) in enumerate(spans):
            if c1 > c_foc_lo and c0 < c_foc_hi:
                w_lo_idx = min(w_lo_idx, wi)
                w_hi_idx = max(w_hi_idx, wi + 1)
        if w_lo_idx >= w_hi_idx:
            w_lo_idx = min(len(ws) - 1, max(0, len(ws) // 2))
            w_hi_idx = w_lo_idx + 1

        left_k = " ".join(ws[:w_lo_idx])
        mid_k = " ".join(ws[w_lo_idx:w_hi_idx])
        right_k = " ".join(ws[w_hi_idx:])
        return " ".join(ws), left_k, mid_k, right_k, norm_sc


class HeavyDualStreamJudge:
    """Co-resident `roberta-large` (FP16 MaskedLM) + `gpt2-xl` (FP16 CausalLM) batch-128 rescorer."""

    def __init__(self, mlm_name: str = "roberta-large", clm_name: str = "gpt2-xl"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = torch.float16 if self.device.type == "cuda" else torch.float32
        t0 = time.time()
        self.tok_mlm = AutoTokenizer.from_pretrained(mlm_name, local_files_only=True)
        self.mdl_mlm = AutoModelForMaskedLM.from_pretrained(mlm_name, dtype=dt, local_files_only=True).to(self.device)
        self.mdl_mlm.eval()

        self.tok_clm = AutoTokenizer.from_pretrained(clm_name, local_files_only=True)
        self.tok_clm.pad_token = self.tok_clm.eos_token
        self.mdl_clm = AutoModelForCausalLM.from_pretrained(clm_name, dtype=dt, local_files_only=True).to(self.device)
        self.mdl_clm.eval()

        vram_gb = torch.cuda.memory_allocated() / (1024**3) if self.device.type == "cuda" else 0.0
        print(
            f"[Blade1-Judge] Mounted {mlm_name} + {clm_name} ({vram_gb:.2f} GB GDDR6) in {time.time()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def score_causal(self, texts: list[str], batch_size: int = 48) -> list[float]:
        out: list[float] = []
        for b0 in range(0, len(texts), batch_size):
            chunk = [x if x.strip() else "." for x in texts[b0 : b0 + batch_size]]
            enc = self.tok_clm(chunk, return_tensors="pt", padding=True, truncation=True, max_length=160)
            ids = enc["input_ids"].to(self.device)
            att = enc["attention_mask"].to(self.device)
            logits = self.mdl_clm(input_ids=ids, attention_mask=att).logits
            # Slice vocabulary softmax in 16-sequence micro-rows to keep peak GDDR6 < 4.7 GB (0 PCIe swap)
            for r0 in range(0, logits.size(0), 16):
                lg = logits[r0 : r0 + 16, :-1, :].float()
                tg = ids[r0 : r0 + 16, 1:].unsqueeze(-1)
                mk = att[r0 : r0 + 16, 1:].float()
                tok_lp = (lg.gather(-1, tg).squeeze(-1) - torch.logsumexp(lg, dim=-1)) * mk
                out.extend(tok_lp.sum(dim=-1).cpu().tolist())
            del logits
        return out

    @torch.inference_mode()
    def score_masked_spans(
        self, triples: list[tuple[str, str, str]], batch_size: int = 64
    ) -> list[float]:
        """Exact left-to-right within-span Masked PLL conditioned on BOTH left and right context."""
        bos_id = self.tok_mlm.bos_token_id
        eos_id = self.tok_mlm.eos_token_id
        pad_id = self.tok_mlm.pad_token_id
        mask_id = self.tok_mlm.mask_token_id

        jobs = []  # (item_idx, mask_pos_in_seq, target_tok_id, seq_ids)
        scores = [0.0] * len(triples)

        for idx, (l_str, m_str, r_str) in enumerate(triples):
            if not m_str.strip():
                continue
            l_clean = l_str.strip()
            m_clean = (" " + m_str.strip()) if l_clean else m_str.strip()
            r_clean = (" " + r_str.strip()) if r_str.strip() else ""

            l_ids = self.tok_mlm.encode(l_clean, add_special_tokens=False) if l_clean else []
            m_ids = self.tok_mlm.encode(m_clean, add_special_tokens=False)
            r_ids = self.tok_mlm.encode(r_clean, add_special_tokens=False) if r_clean else []

            if len(l_ids) > 56:
                l_ids = l_ids[-56:]
            if len(r_ids) > 56:
                r_ids = r_ids[:56]
            if len(m_ids) > 12:
                m_ids = m_ids[:12]
            K = len(m_ids)
            if K == 0:
                continue

            base_prefix = [bos_id] + l_ids
            base_suffix = r_ids + [eos_id]
            pos0 = len(base_prefix)
            for k in range(K):
                seq = base_prefix + m_ids[:k] + ([mask_id] * (K - k)) + base_suffix
                jobs.append((idx, pos0 + k, m_ids[k], seq))

        for b0 in range(0, len(jobs), batch_size):
            batch = jobs[b0 : b0 + batch_size]
            max_len = max(len(x[3]) for x in batch)
            ids_t = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=self.device)
            att_t = torch.zeros((len(batch), max_len), dtype=torch.long, device=self.device)
            for bi, (_, _, _, seq) in enumerate(batch):
                L = len(seq)
                ids_t[bi, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
                att_t[bi, :L] = 1
            logits = self.mdl_mlm(input_ids=ids_t, attention_mask=att_t).logits
            for bi, (item_idx, mpos, tgt_id, _) in enumerate(batch):
                lp = torch.log_softmax(logits[bi, mpos].float(), dim=-1)
                scores[item_idx] += float(lp[tgt_id].item())
        return scores


def build_rune_to_surfaces(homo_data: dict) -> dict[tuple[int, ...], list[str]]:
    import sys
    sys.path.insert(0, r"<LOCAL_PATH>")
    import skipdecode as sk

    r2s: dict[tuple[int, ...], list[str]] = {}
    for entry in homo_data["gp_words"]:
        forms = [f[0] for f in entry.get("forms", []) if f and f[0]]
        if not forms:
            continue
        key = tuple(sk.eng_to_idx(forms[0].replace("'", "")))
        r2s[key] = forms[:2]
    return r2s


def runes_to_word(r_seq: list[int], r2s: dict[tuple[int, ...], list[str]]) -> list[str]:
    forms = r2s.get(tuple(r_seq))
    if forms:
        return forms
    return ["".join(GP_TOKENS[x] for x in r_seq).lower()]


def adjudicate_fusion(
    fusion: dict, judge: HeavyDualStreamJudge, seg: ExactKeySegmenter, r2s: dict[tuple[int, ...], list[str]]
) -> dict:
    t0 = time.time()
    C = list(fusion["C"])
    P = list(fusion["P_base"])
    slots = fusion["slots"]
    M = len(slots)
    T = len(C)
    supp = float(fusion["supp"])

    cur_words: list[str] = []
    for m, sl in enumerate(slots):
        r_m = P[sl["start"] : sl["start"] + sl["len"]]
        cur_words.append(runes_to_word(r_m, r2s)[0])

    def render_window_parts(m_lo: int, m_hi: int, win_lo: int, win_hi: int, rep_words: list[str]):
        left_p, mid_p, right_p = [], [], []
        for idx in range(win_lo, win_hi):
            w = rep_words[idx - m_lo] if (m_lo <= idx <= m_hi) else cur_words[idx]
            if slots[idx]["ss"] == 1:
                w = w.capitalize()
            if slots[idx]["per"] == 1:
                w = w + "."
            if idx < m_lo:
                left_p.append(w)
            elif idx <= m_hi:
                mid_p.append(w)
            else:
                right_p.append(w)
        l_s, m_s, r_s = " ".join(left_p), " ".join(mid_p), " ".join(right_p)
        full_s = " ".join(x for x in (l_s, m_s, r_s) if x)
        return full_s, l_s, m_s, r_s

    is_skip = supp > 1e-6
    W_WFST = 1.00
    W_XL_P = 0.28 if is_skip else 0.26
    W_MLM_P = 0.24 if is_skip else 0.24
    W_XL_K = 0.20 if is_skip else 0.24
    W_MLM_K = 0.14 if is_skip else 0.16

    island_flips = 0
    # Pass 1: Multi-Word Disagreement Islands [m_lo .. m_hi]
    islands = fusion.get("islands", [])
    if islands:
        p_full_list, p_trip_list, k_full_list, k_trip_list, meta_map = [], [], [], [], []
        for ii, isl in enumerate(islands):
            m_lo, m_hi = isl["m_lo"], isl["m_hi"]
            sp_s, sp_e = isl["span_s"], isl["span_e"]
            win_lo, win_hi = max(0, m_lo - 18), min(M, m_hi + 19)
            t_k0, t_k1 = max(0, sp_s - 42), min(T, sp_e + 42)

            for ci, cand in enumerate(isl["cands"]):
                r_span = cand["r"]
                P_tmp = P[:]
                P_tmp[sp_s:sp_e] = r_span
                rep_ws = []
                off = 0
                for m in range(m_lo, m_hi + 1):
                    L = slots[m]["len"]
                    rep_ws.append(runes_to_word(r_span[off : off + L], r2s)[0])
                    off += L
                pf, pl, pm, pr = render_window_parts(m_lo, m_hi, win_lo, win_hi, rep_ws)
                kf, kl, km, kr, _ = seg.reconstruct_key_parts(C, P_tmp, t_k0, t_k1, sp_s, sp_e, supp)
                p_full_list.append(pf)
                p_trip_list.append((pl, pm, pr))
                k_full_list.append(kf)
                k_trip_list.append((kl, km, kr))
                meta_map.append((ii, ci))

        xl_p = judge.score_causal(p_full_list)
        mlm_p = judge.score_masked_spans(p_trip_list)
        xl_k = judge.score_causal(k_full_list)
        mlm_k = judge.score_masked_spans(k_trip_list)

        grouped: dict[int, list[tuple[int, float]]] = {}
        for idx, (ii, ci) in enumerate(meta_map):
            w_rel = float(islands[ii]["cands"][ci]["wfst_rel"])
            tot = W_WFST * w_rel + W_XL_P * xl_p[idx] + W_MLM_P * mlm_p[idx] + W_XL_K * xl_k[idx] + W_MLM_K * mlm_k[idx]
            grouped.setdefault(ii, []).append((ci, tot))

        for ii, items in grouped.items():
            isl = islands[ii]
            sp_s, sp_e = isl["span_s"], isl["span_e"]
            cur_r = P[sp_s:sp_e]
            cur_ci = next((ci for ci, c in enumerate(isl["cands"]) if c["r"] == cur_r), 0)
            cur_sc = dict(items)[cur_ci]
            best_ci, best_sc = max(items, key=lambda x: x[1])
            if best_ci != cur_ci and best_sc > cur_sc + (0.65 if is_skip else 0.45):
                r_win = isl["cands"][best_ci]["r"]
                P[sp_s:sp_e] = r_win
                off = 0
                for m in range(isl["m_lo"], isl["m_hi"] + 1):
                    L = slots[m]["len"]
                    cur_words[m] = runes_to_word(r_win[off : off + L], r2s)[0]
                    off += L
                island_flips += 1

    # Pass 2 & Pass 3: Iterative Batched Single-Slot Dual-Stream Tie Adjudication
    slot_flips = 0
    for sweep in range(2):
        p_full_list, p_trip_list, k_full_list, k_trip_list, smap = [], [], [], [], []
        active_slots = []
        for m, sl in enumerate(slots):
            alts = sl["alts"]
            if len(alts) <= 1:
                continue
            cur_r = P[sl["start"] : sl["start"] + sl["len"]]
            # Only adjudicate slots with a competitive structural alternative (within 3.4 nats)
            comp = [a for a in alts if a["r"] == cur_r or float(a["wfst_rel"]) >= -3.4 or float(a["omp_rel"]) >= -2.6]
            if len(comp) <= 1:
                continue
            active_slots.append((m, comp))
            win_lo, win_hi = max(0, m - 18), min(M, m + 19)
            sp_s, sp_e = sl["start"], sl["start"] + sl["len"]
            t_k0, t_k1 = max(0, sp_s - 40), min(T, sp_e + 40)

            for ai, alt in enumerate(comp):
                P_tmp = P[:]
                P_tmp[sp_s:sp_e] = alt["r"]
                kf, kl, km, kr, _ = seg.reconstruct_key_parts(C, P_tmp, t_k0, t_k1, sp_s, sp_e, supp)
                for form in runes_to_word(alt["r"], r2s):
                    pf, pl, pm, pr = render_window_parts(m, m, win_lo, win_hi, [form])
                    p_full_list.append(pf)
                    p_trip_list.append((pl, pm, pr))
                    k_full_list.append(kf)
                    k_trip_list.append((kl, km, kr))
                    smap.append((len(active_slots) - 1, ai, form))

        if not active_slots:
            break
        xl_p = judge.score_causal(p_full_list)
        mlm_p = judge.score_masked_spans(p_trip_list)
        xl_k = judge.score_causal(k_full_list)
        mlm_k = judge.score_masked_spans(k_trip_list)

        best_per_alt: dict[tuple[int, int], tuple[float, str]] = {}
        for idx, (si, ai, form) in enumerate(smap):
            m, comp = active_slots[si]
            alt = comp[ai]
            st_sc = 0.78 * float(alt["wfst_rel"]) + 0.22 * max(-4.0, float(alt["omp_rel"]))
            tot = W_WFST * st_sc + W_XL_P * xl_p[idx] + W_MLM_P * mlm_p[idx] + W_XL_K * xl_k[idx] + W_MLM_K * mlm_k[idx]
            prev = best_per_alt.get((si, ai))
            if prev is None or tot > prev[0]:
                best_per_alt[(si, ai)] = (tot, form)

        flips_this = 0
        margin = 0.72 if is_skip else 0.58
        for si, (m, comp) in enumerate(active_slots):
            sl = slots[m]
            sp_s, sp_e = sl["start"], sl["start"] + sl["len"]
            cur_r = P[sp_s:sp_e]
            cur_ai = next((ai for ai, a in enumerate(comp) if a["r"] == cur_r), 0)
            cur_sc, cur_f = best_per_alt[(si, cur_ai)]
            cur_words[m] = cur_f
            best_ai, (best_sc, best_f) = max(
                ((ai, best_per_alt[(si, ai)]) for ai in range(len(comp))), key=lambda x: x[1][0]
            )
            if best_ai != cur_ai and best_sc > cur_sc + margin:
                P[sp_s:sp_e] = comp[best_ai]["r"]
                cur_words[m] = best_f
                flips_this += 1
                slot_flips += 1
        if flips_this == 0:
            break

    # Compute Global Archaic/Philosophical Dual-Stream Fluency Score (for LP2 vs Shuffled Null discrimination!)
    p_chunks, k_chunks = [], []
    for c0 in range(0, M, 32):
        c1 = min(M, c0 + 32)
        pf, _, _, _ = render_window_parts(c0, c0, c0, c1, [cur_words[c0]])
        p_chunks.append(pf)
        ts, te = slots[c0]["start"], slots[c1 - 1]["start"] + slots[c1 - 1]["len"]
        kf, _, _, _, _ = seg.reconstruct_key_parts(C, P, ts, te, ts, te, supp)
        k_chunks.append(kf)

    p_xl_tot = sum(judge.score_causal(p_chunks))
    k_xl_tot = sum(judge.score_causal(k_chunks))

    # Format rune output text matching c23_running_key.py
    rune_out = []
    for m, sl in enumerate(slots):
        w_runes = "".join(GP_RUNES[r] for r in P[sl["start"] : sl["start"] + sl["len"]])
        rune_out.append(w_runes + ("." if sl["per"] == 1 else "-"))

    return {
        "final_P": P,
        "final_words": cur_words,
        "plaintext_runes_formatted": "\n".join(
            "".join(rune_out[i : i + 12]) for i in range(0, len(rune_out), 12)
        ) + "\n",
        "island_flips": island_flips,
        "slot_flips": slot_flips,
        "gpt2xl_p_per_rune": round(p_xl_tot / max(1, T), 5),
        "gpt2xl_k_per_rune": round(k_xl_tot / max(1, T), 5),
        "gpt2xl_dual_per_rune": round((p_xl_tot + k_xl_tot) / max(1, T), 5),
        "judge_sec": round(time.time() - t0, 2),
    }
