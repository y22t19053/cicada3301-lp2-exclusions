#!/usr/bin/env python3
"""
expand_c20_corpus_and_dict.py —
1. Fetch ~75 high-priority classic public-domain texts via curl.exe (all 19 never-run R12-C2 esoteric/philosophical
   Gutenberg IDs + 56 Victorian sci-fi, cryptography, detective, philosophy, Shakespeare, KJV, and classic novels).
2. Append ONLY newly added texts into running_keys_new_gp.bin (so we don't re-sweep the 43.5M runes already swept in Wave 1!),
   plus build a 60,000-word frequency-ranked English GP dictionary (english_words_gp.txt) and 3 Wave-2 planted controls!
"""
import codecs
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"<LOCAL_PATH>")
CICADA = ROOT / "cicada3301"
OUT = ROOT / "c20_32core"
CACHE = OUT / "gutenberg_cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CICADA / "challenges"))
import _common as C          # noqa: E402,F401
import skipdecode as sk      # noqa: E402
import c20_mock_book as M20  # noqa: E402
from lp import gematria as gp  # noqa: E402

N = 29
WORD_RE = re.compile(r"[A-Za-z]+")

# Wave 2 expanded Gutenberg list (all outside Wave 1's 17 texts and outside liber-primus/data/keys/)
WAVE2_PG = [
    # All 19 never-run R12-C2 esoteric/philosophical Gutenberg texts
    ("r12c2_plotinus_enneads", 71455),
    ("r12c2_plotinus_select", 16929),
    ("r12c2_apuleius_golden_ass", 1666),
    ("r12c2_epictetus_discourses", 10661),
    ("r12c2_seneca_letters", 56075),
    ("r12c2_plato_phaedo", 1658),
    ("r12c2_plato_phaedrus", 1636),
    ("r12c2_swedenborg_heaven_hell", 33443),
    ("r12c2_swedenborg_divine_love", 32020),
    ("r12c2_swedenborg_new_jerusalem", 33244),
    ("r12c2_boehme_aurora", 49582),
    ("r12c2_kempis_imitation", 1653),
    ("r12c2_william_law_call", 41453),
    ("r12c2_inge_mysticism", 43477),
    ("r12c2_underhill_mysticism", 45332),
    ("r12c2_underhill_practical", 24459),
    ("r12c2_james_varieties", 621),
    ("r12c2_augustine_city_of_god", 45304),
    ("r12c2_aquinas_summa1", 17611),
    ("r12c2_bruno_heroic", 19833),
    ("r12c2_ginsburg_kabbalah", 69243),
    ("r12c2_enoch_charles", 77935),
    ("r12c2_frazer_golden_bough", 3623),
    # Wells / Verne / Cryptographic & Cipher Fiction (Gold-Bug, Dancing Men!) / Gothic / Weird
    ("wells_war_of_the_worlds", 36),
    ("wells_invisible_man", 5230),
    ("wells_island_dr_moreau", 159),
    ("wells_country_of_the_blind", 11870),
    ("doyle_sherlock_adventures", 1661),
    ("doyle_sherlock_return_dancing_men", 108),
    ("doyle_sherlock_hound", 2852),
    ("doyle_sherlock_scarlet", 244),
    ("doyle_sherlock_memoirs", 834),
    ("poe_works_v2_gold_bug", 2148),
    ("poe_works_v3", 2149),
    ("poe_works_v4", 2150),
    ("poe_works_v5", 2151),
    ("verne_20000_leagues", 164),
    ("verne_journey_center_earth", 18857),
    ("verne_80_days", 103),
    ("shelley_frankenstein", 84),
    ("stoker_dracula", 345),
    ("stevenson_jekyll_hyde", 43),
    ("stevenson_treasure_island", 120),
    ("wilde_dorian_gray", 174),
    ("chambers_king_in_yellow", 8492),
    ("machen_great_god_pan", 389),
    ("bierce_devils_dictionary", 972),
    ("dunsany_gods_of_pegumb", 8395),
    # Philosophy, Renaissance, Mathematics, Classics, Cicada Canon Adjacent
    ("bunyan_pilgrims_progress", 131),
    ("browne_religio_hydriotaphia_cyrus", 586),
    ("bacon_essays", 575),
    ("bacon_advancement_learning", 5500),
    ("bacon_new_atlantis", 2434),
    ("more_utopia", 2130),
    ("hobbes_leviathan", 3207),
    ("locke_human_understanding", 10615),
    ("hume_human_understanding", 9662),
    ("spinoza_ethics", 3800),
    ("descartes_method", 59),
    ("kant_pure_reason", 4280),
    ("russell_problems_philosophy", 5827),
    ("rouse_ball_math_recreations", 26839),
    ("einstein_relativity", 5001),
    ("darwin_origin_species", 1228),
    ("boethius_consolation", 14328),
    ("lucretius_nature_things", 785),
    ("homer_odyssey_butler", 1727),
    ("homer_iliad_lang", 6130),
    ("dante_divine_comedy_longfellow", 1004),
    ("swift_gulliver", 829),
    ("defoe_robinson_crusoe", 521),
    ("cervantes_don_quixote", 996),
    ("shakespeare_complete", 100),
    ("kjv_complete", 10),
    ("emerson_essays_1", 16643),
    ("whitman_leaves_of_grass", 1322),
    ("us_founding_documents", 1),
    ("twain_mysterious_stranger", 3186),
    ("melville_bartleby_piazza", 15859),
    ("conrad_heart_of_darkness", 219),
    ("joyce_dubliners", 2814),
    ("kafka_metamorphosis", 5200),
]


def fetch_one(item):
    label, pg_id = item
    dest = CACHE / f"{label}.txt"
    if dest.exists() and dest.stat().st_size > 3000:
        return label, dest.stat().st_size, "cached"
    url = f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt"
    try:
        subprocess.run(
            ["curl.exe", "-sL", "--max-time", "25", "-A", "Mozilla/5.0", url, "-o", str(dest)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if dest.exists() and dest.stat().st_size > 3000:
            head = dest.read_bytes()[:400]
            if b"<!DOCTYPE html" in head or b"<html" in head:
                dest.unlink(missing_ok=True)
                return label, 0, "html_err"
            return label, dest.stat().st_size, "downloaded"
    except Exception:
        pass
    dest.unlink(missing_ok=True)
    return label, 0, "failed"


def text_to_gp_bytes(txt: str) -> bytes:
    s = txt.find("*** START OF")
    if s != -1:
        nl = txt.find("\n", s)
        if nl != -1:
            txt = txt[nl + 1:]
    e = txt.find("*** END OF")
    if e != -1:
        txt = txt[:e]
    out = bytearray()
    for m in WORD_RE.finditer(txt):
        out.extend(sk.eng_to_idx(m.group().lower()))
    return bytes(out)


def main():
    print(f"[1/4] Parallel curl fetch of {len(WAVE2_PG)} Gutenberg texts (12 workers)...", flush=True)
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for label, sz, st in ex.map(fetch_one, WAVE2_PG):
            if sz > 0:
                ok_cnt += 1
    print(f"  Available in cache from Wave 2 list: {ok_cnt}/{len(WAVE2_PG)}", flush=True)

    # Load Wave 1 index so we don't duplicate already-swept texts in running_keys_wave2_gp.bin
    w1_idx_path = OUT / "running_keys_index.json"
    w1_names = set()
    if w1_idx_path.exists():
        w1_names = {d["name"] for d in json.loads(w1_idx_path.read_text(encoding="utf-8"))}

    print("[2/4] Packing NEW Wave-2 running-key corpus + extracting 60,000-word English GP dictionary...", flush=True)
    w2_blob = bytearray()
    w2_index = []
    word_counts = Counter()

    def add_w2(name: str, data: bytes):
        if len(data) < 400:
            return
        off = len(w2_blob)
        w2_blob.extend(data)
        w2_blob.extend(b"\xff" * 64)
        w2_index.append({"name": name, "offset": off, "length": len(data)})

    # Built-in special texts (Zen of Python repeated 12x + LP1 solved pages repeated 4x)
    import this  # noqa: F401
    zen = codecs.encode(this.s, "rot13")
    add_w2("special:pep20_this_x12", text_to_gp_bytes((zen + " ") * 12))

    lp1_truth = CICADA / "challenges" / "c21_lp1_truth.json"
    if lp1_truth.exists():
        secs = json.loads(lp1_truth.read_text(encoding="utf-8"))["sections"]
        lp1_bytes = bytes(x for s in secs for x in s["plain"]) * 4
        add_w2("special:lp1_solved_x4", lp1_bytes)

    # Scan all cached Gutenberg files for both word dictionary and new Wave 2 running keys
    for fp in sorted(CACHE.glob("*.txt")):
        tag = f"ext:{fp.stem}"
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        for m in WORD_RE.finditer(raw[:2500000]):
            w = m.group().upper()
            if 3 <= len(w) <= 22:
                word_counts[w] += 1
        if tag not in w1_names:
            b = text_to_gp_bytes(raw)
            add_w2(tag, b)

    # Also harvest words from repo texts (e.g., Moby Dick, thematic.txt) for the dictionary
    for dp, _, fn in os.walk(CICADA / "liber-primus" / "data" / "keys"):
        for fname in fn:
            if fname.endswith(".txt"):
                raw = (Path(dp) / fname).read_text(encoding="utf-8", errors="ignore")[:1500000]
                for m in WORD_RE.finditer(raw):
                    w = m.group().upper()
                    if 3 <= len(w) <= 22:
                        word_counts[w] += 1

    (OUT / "running_keys_wave2_gp.bin").write_bytes(bytes(w2_blob))
    (OUT / "running_keys_wave2_index.json").write_text(json.dumps(w2_index, indent=2), encoding="utf-8")
    print(f"  NEW Wave-2 running-key bank: {len(w2_index)} docs, {len(w2_blob):,} GP runes", flush=True)

    # Deduplicate words by their GP index tuple! (e.g., K->C, V->U, Q->C, Z->S)
    seen_gp = set()
    gp_dict_lines = []
    for w, freq in word_counts.most_common(140000):
        idx = tuple(sk.eng_to_idx(w.lower()))
        if 3 <= len(idx) <= 20 and idx not in seen_gp:
            seen_gp.add(idx)
            gp_dict_lines.append(w + "\t" + ",".join(str(x) for x in idx))
            if len(gp_dict_lines) >= 65000:
                break
    (OUT / "english_words_gp.tsv").write_text("\n".join(gp_dict_lines) + "\n", encoding="utf-8")
    print(f"  Unique GP dictionary words exported: {len(gp_dict_lines):,}", flush=True)

    # Also export ALL words (including length 1..20) for printed-word alignment checking!
    all_gp_words = set()
    for w, freq in word_counts.most_common(200000):
        if freq >= 2:
            idx = tuple(sk.eng_to_idx(w.lower()))
            if 1 <= len(idx) <= 20:
                all_gp_words.add(",".join(str(x) for x in idx))
    for single in ("24", "10", "3"):  # A=24, I=10, O=3
        all_gp_words.add(single)
    (OUT / "english_wordset_all_gp.txt").write_text("\n".join(sorted(all_gp_words)) + "\n", encoding="utf-8")
    print(f"  Full GP wordset (len 1..20, freq>=2): {len(all_gp_words):,}", flush=True)

    # [3/4] Export Tier 2 & Tier 3 word-boundary skeletons so C++ can use exact word marks!
    for t in (2, 3):
        raw = (CICADA / "challenges" / "c20" / f"tier{t}.txt").read_text(encoding="utf-8")
        clean = raw.replace("\r", "").replace("\n", "").replace("/", "").replace("%", "")
        word_ends = []
        pos = 0
        for s in clean.split("."):
            if not s:
                continue
            for w in s.split("-"):
                if not w:
                    continue
                pos += len(gp.runes_to_indices(w))
                word_ends.append(pos)
        (OUT / f"tier{t}_word_ends.json").write_text(json.dumps(word_ends), encoding="utf-8")

    # [4/4] Generate 3 Wave-2 synthetic planted controls (Progressive, Running-Sum, Order-Free Transposed+Vig)
    print("[4/4] Generating Wave-2 planted controls (Progressive, Running-Sum, OrderFree-Transposed)...", flush=True)
    moby = (CICADA / "liber-primus" / "data" / "keys" / "armada18" / "melville_moby_dick.txt").read_text(encoding="utf-8", errors="ignore")
    stream = list(text_to_gp_bytes(moby[200000:450000]))
    rng = random.Random(202612152)

    def make_tier3_plant(plain_slice, K_seq, tag):
        out, j, cp = [], 0, None
        for p_val in plain_slice:
            while True:
                c = (p_val + K_seq[j]) % N
                j += 1
                if c == cp and rng.random() < 0.813:
                    continue
                cp = c
                out.append(c)
                break
        for f_idx in (65, 190, 310):
            if f_idx < len(out):
                out.insert(f_idx, 0)
        com = M20.make_commit(plain_slice, nonce=tag)
        return {
            "tier": 301,
            "tag": tag,
            "printed_runes": out,
            "plaintext_len": len(plain_slice),
            "plaintext_sha256": com["plaintext_sha256"],
            "block_hashes_padded": com["block_hashes_padded"],
        }

    # Plant A: Per-rune Progressive Vigenere KW="CHRONICLE" + step s=7
    kw_a = gp.keyword_to_indices("CHRONICLE")
    K_a = [(kw_a[j % len(kw_a)] + 7 * j) % N for j in range(3000)]
    (OUT / "plant_w2_progressive.json").write_text(
        json.dumps(make_tier3_plant(stream[1000:1430], K_a, "plant_prog"), indent=2), encoding="utf-8"
    )

    # Plant B: Running-Sum of Keyword KW="LABYRINTH"
    kw_b = gp.keyword_to_indices("LABYRINTH")
    K_b = [0] * 3000
    K_b[0] = kw_b[0]
    for j in range(1, 3000):
        K_b[j] = (K_b[j - 1] + kw_b[j % len(kw_b)]) % N
    (OUT / "plant_w2_runsum.json").write_text(
        json.dumps(make_tier3_plant(stream[3000:3430], K_b, "plant_rsum"), indent=2), encoding="utf-8"
    )

    # Plant C: Transposed + Monoalphabetic Plaintext under Periodic Keyword KW="PILGRIM" (R49-T1 Order-Free test!)
    p_c = list(stream[5000:5430])
    # Apply Atbash+5 monoalphabetic layer AND columnar transposition (width 9)!
    p_sub = [(28 - x + 5) % N for x in p_c]
    p_trans = [p_sub[i] for col in range(9) for i in range(col, len(p_sub), 9)]
    kw_c = gp.keyword_to_indices("PILGRIM")
    K_c = [kw_c[j % len(kw_c)] for j in range(3000)]
    (OUT / "plant_w2_orderfree.json").write_text(
        json.dumps(make_tier3_plant(p_trans, K_c, "plant_orderfree"), indent=2), encoding="utf-8"
    )
    print("WAVE 2 CORPUS, 65K GP DICTIONARY & 3 PLANTED CONTROLS READY!", flush=True)


if __name__ == "__main__":
    main()
