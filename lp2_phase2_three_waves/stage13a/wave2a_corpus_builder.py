"""Stage 2 Wave 2A Corpus & Multi-Register Profile Builder (106 Cicada Books + German + Latin + Word-Compound Pinyin).

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
WORK_S2 = os.path.join(HERE, "work_s2")
os.makedirs(WORK_S2, exist_ok=True)

REPO = r"<LOCAL_PATH>"
LP_ROOT = os.path.join(REPO, "liber-primus")

for p in (HERE, PRIV_ROOT, os.path.join(REPO, "challenges"), os.path.join(LP_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _common  # noqa: F401, E402
import skipdecode as sk  # noqa: E402

GERMAN_GUTENBERG_TARGETS = [
    (2229, "goethe_faust_part1_de"),
    (2230, "goethe_faust_part2_de"),
    (7205, "nietzsche_zarathustra_de"),
    (7207, "nietzsche_jenseits_gut_boese_de"),
    (7206, "nietzsche_goetzen_daemmerung_de"),
    (7203, "nietzsche_geburt_tragoedie_de"),
    (25717, "novalis_schriften_de"),
    (38850, "schopenhauer_aphorismen_de"),
    (10800, "kant_kritik_reinen_vernunft_de"),
]

EMBEDDED_GERMAN_HERMETIC_FALLBACK = """
Alles Vergängliche ist nur ein Gleichnis; Das Unzulängliche, hier wird's Ereignis; Das Unbeschreibliche,
hier ist's getan; Das Ewig-Weibliche zieht uns hinan. Habe nun, ach! Philosophie, Juristerei und Medizin,
und leider auch Theologie durchaus studiert, mit heißem Bemühn. Da steh ich nun, ich armer Tor, und bin so klug
als wie zuvor! Dass ich erkenne, was die Welt im Innersten zusammenhält, schau alle Wirkenskraft und Samen,
und tu nicht mehr in Worten kramen. Im Anfang war die Tat! Wer immer strebend sich bemüht, den können wir erlösen.
Also sprach Zarathustra: Ich lehre euch den Übermenschen. Der Mensch ist Etwas, das überwunden werden soll.
Man muss noch Chaos in sich haben, um einen tanzenden Stern gebären zu können. Gott ist tot!
Vom Aufgang der Sonne bis zu ihrem Niedergang: wie oben, also auch unten; wie innen, also auch außen.
In der Signatura Rerum liegt das Mysterium Magnum verborgen; wer sich selbst erkennt, erkennt den Ungrund aller Dinge.
"""


def ensure_german_corpus() -> str:
    de_dir = os.path.join(PRIV_ROOT, "corpus_raw", "german_verified")
    os.makedirs(de_dir, exist_ok=True)
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        for gid, slug in GERMAN_GUTENBERG_TARGETS:
            out_p = os.path.join(de_dir, f"pg{gid}_{slug}.txt")
            if os.path.isfile(out_p) and os.path.getsize(out_p) > 2000:
                continue
            for url in (
                f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
            ):
                r = subprocess.run([curl_bin, "-fsSL", "--max-time", "18", "-o", out_p, url])
                if r.returncode == 0 and os.path.isfile(out_p) and os.path.getsize(out_p) > 2000:
                    break
                if os.path.isfile(out_p):
                    os.remove(out_p)
    fb_p = os.path.join(de_dir, "embedded_hermetic_faust_zarathustra_boehme_de.txt")
    if not os.path.isfile(fb_p):
        open(fb_p, "w", encoding="utf-8").write(EMBEDDED_GERMAN_HERMETIC_FALLBACK * 8)
    return de_dir


def strip_gutenberg_boilerplate(raw: str) -> str:
    s_i = raw.find("*** START")
    e_i = raw.find("*** END")
    if s_i != -1:
        nl = raw.find("\n", s_i)
        if nl != -1:
            raw = raw[nl + 1 : e_i] if (e_i != -1 and e_i > nl) else raw[nl + 1 :]
    return raw


def fold_german_or_latin_ascii(text: str, is_german: bool = False) -> str:
    if is_german:
        text = (
            text.replace("ä", "ae").replace("Ä", "Ae")
            .replace("ö", "oe").replace("Ö", "Oe")
            .replace("ü", "ue").replace("Ü", "Ue")
            .replace("ß", "ss")
        )
    text = text.replace("æ", "ae").replace("Æ", "Ae").replace("œ", "oe").replace("Œ", "Oe").replace("þ", "th").replace("ð", "th")
    return unicodedata.normalize("NFKD", text)


def text_to_gp29_and_gp36(text: str, is_german: bool = False) -> tuple[bytes, bytes]:
    folded = fold_german_or_latin_ascii(text, is_german=is_german)
    letters_only = "".join(ch for ch in folded if "A" <= ch <= "Z" or "a" <= ch <= "z")
    gp29 = bytes(sk.eng_to_idx(letters_only)) if len(letters_only) >= 120 else b""

    out36 = bytearray()
    tok_re = re.compile(r"[A-Za-z]+|[.,:;?!\"'\n]")
    prev_sp = True
    for m in tok_re.finditer(folded):
        g = m.group()
        c0 = g[0]
        if ("A" <= c0 <= "Z") or ("a" <= c0 <= "z"):
            if not prev_sp and out36 and out36[-1] < 29:
                out36.append(29)
            out36.extend(sk.eng_to_idx(g))
            prev_sp = False
        elif c0 == ".":
            out36.append(30); prev_sp = True
        elif c0 == ",":
            out36.append(31); prev_sp = True
        elif c0 in ":;":
            out36.append(32); prev_sp = True
        elif c0 in "\"'":
            out36.append(33)
        elif c0 in "?!":
            out36.append(34); prev_sp = True
        elif c0 == "\n":
            if out36 and out36[-1] != 35:
                out36.append(35); prev_sp = True
    return gp29, bytes(out36) if len(out36) >= 150 else b""


def chinese_to_wordcompound_pinyin_gp29_and_gp36(text: str) -> tuple[bytes, bytes]:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return b"", b""

    clauses = re.findall(r"[\u4e00-\u9fff]+|[。，；？！]", text)
    if sum(len(x) for x in clauses if "\u4e00" <= x[0] <= "\u9fff") < 80:
        return b"", b""

    gp29_buf = bytearray()
    gp36_buf = bytearray()
    for cl in clauses:
        if cl in "。？！":
            gp36_buf.append(30); continue
        if cl in "，；":
            gp36_buf.append(31); continue
        syls = [re.sub(r"[^a-z]", "", s.lower().replace("ü", "u")) for s in lazy_pinyin(cl, style=Style.NORMAL, errors="ignore")]
        syls = [s for s in syls if s]
        if not syls:
            continue
        gp29_buf.extend(sk.eng_to_idx("".join(syls)))
        i, n = 0, len(syls)
        while i < n:
            rem = n - i
            step = 2 if (rem >= 2 and ((i + cl.__hash__()) % 4 != 3)) else 1
            if rem == 3 and (i % 3 == 0):
                step = 3
            comp = "".join(syls[i : i + step])
            if gp36_buf and gp36_buf[-1] < 29:
                gp36_buf.append(29)
            gp36_buf.extend(sk.eng_to_idx(comp))
            i += step
    return bytes(gp29_buf), bytes(gp36_buf)


def build_wave2a_corpora_and_profiles() -> dict:
    gp29_bin = os.path.join(WORK_S2, "wave2a_all106_multireg_gp29.bin")
    gp36_bin = os.path.join(WORK_S2, "wave2a_all106_multireg_gp36.bin")
    meta_json = os.path.join(WORK_S2, "wave2a_corpora_index.json")
    prof_npy = os.path.join(WORK_S2, "wave2a_register_profiles.npz")

    if all(os.path.isfile(p) and os.path.getsize(p) > 10_000 for p in (gp29_bin, gp36_bin, meta_json, prof_npy)):
        return json.load(open(meta_json, "r", encoding="utf-8"))

    t0 = time.time()
    de_dir = ensure_german_corpus()
    SEP = bytes([255] * 32)
    chunks29, streams29, off29 = [], [], 0
    chunks36, streams36, off36 = [], [], 0

    reg_samples30 = {"en": bytearray(), "pinyin": bytearray(), "de": bytearray(), "la": bytearray()}
    reg_samples29 = {"en": bytearray(), "pinyin": bytearray(), "de": bytearray(), "la": bytearray()}

    def add29(name: str, cat: str, b: bytes):
        nonlocal off29
        if len(b) < 160:
            return
        if chunks29:
            chunks29.append(SEP); off29 += 32
        streams29.append({"id": len(streams29), "name": name, "category": cat, "offset": off29, "length": len(b)})
        chunks29.append(b); off29 += len(b)

    def add36(name: str, cat: str, b: bytes):
        nonlocal off36
        if len(b) < 160:
            return
        if chunks36:
            chunks36.append(SEP); off36 += 32
        streams36.append({"id": len(streams36), "name": name, "category": cat, "offset": off36, "length": len(b)})
        chunks36.append(b); off36 += len(b)

    def push_reg_sample(reg: str, b29: bytes, b36: bytes):
        if len(reg_samples29[reg]) < 2_500_000 and b29:
            reg_samples29[reg].extend(b29[:250_000])
        if len(reg_samples30[reg]) < 2_500_000 and b36:
            arr = np.frombuffer(b36[:250_000], dtype=np.uint8).copy()
            arr[arr >= 29] = 29
            reg_samples30[reg].extend(arr.tobytes())

    cicada_files = []
    for root, _, fs in os.walk(os.path.join(LP_ROOT, "data", "keys")):
        for fn in sorted(fs):
            if fn.endswith((".txt", ".md")):
                cicada_files.append(os.path.join(root, fn))
    for fn in ("kjv.txt", "moby.txt", "pride.txt", "war.txt", "krisyotam_runes.txt", "scream314_lp.md"):
        fp = os.path.join(LP_ROOT, "data", fn)
        if os.path.isfile(fp):
            cicada_files.append(fp)

    n_cicada_books = 0
    for fp in cicada_files:
        raw = strip_gutenberg_boilerplate(open(fp, "r", encoding="utf-8", errors="ignore").read())
        rel_nm = os.path.relpath(fp, os.path.join(LP_ROOT, "data")).replace("\\", "/")
        is_lat = "latin" in rel_nm.lower() or "virgil" in rel_nm.lower() or "cicero" in rel_nm.lower()
        b29, b36 = text_to_gp29_and_gp36(raw, is_german=False)
        if len(b29) >= 160:
            n_cicada_books += 1
            cat = "cicada106_latin" if is_lat else "cicada106_en"
            add29(f"cicada106:{rel_nm}", cat, b29)
            add29(f"cicada106:{rel_nm}:REV", cat + "_rev", b29[::-1])
            add36(f"cicada106:{rel_nm}:K36", cat + "_k36", b36)
            push_reg_sample("la" if is_lat else "en", b29, b36)

    n_de_books = 0
    for fn in sorted(os.listdir(de_dir)):
        if not fn.endswith(".txt"):
            continue
        raw = strip_gutenberg_boilerplate(open(os.path.join(de_dir, fn), "r", encoding="utf-8", errors="ignore").read())
        b29, b36 = text_to_gp29_and_gp36(raw, is_german=True)
        if len(b29) >= 160:
            n_de_books += 1
            add29(f"german:{fn}", "german_12c", b29)
            add29(f"german:{fn}:REV", "german_12c_rev", b29[::-1])
            add36(f"german:{fn}:K36", "german_12c_k36", b36)
            push_reg_sample("de", b29, b36)

    lat_dir = os.path.join(PRIV_ROOT, "blade12b", "latin_corpus_verified")
    n_la_books = 0
    if os.path.isdir(lat_dir):
        for fn in sorted(os.listdir(lat_dir)):
            if not fn.endswith(".txt"):
                continue
            raw = strip_gutenberg_boilerplate(open(os.path.join(lat_dir, fn), "r", encoding="utf-8", errors="ignore").read())
            b29, b36 = text_to_gp29_and_gp36(raw, is_german=False)
            if len(b29) >= 160:
                n_la_books += 1
                add29(f"latin_ver:{fn}", "latin_12c", b29)
                add29(f"latin_ver:{fn}:REV", "latin_12c_rev", b29[::-1])
                add36(f"latin_ver:{fn}:K36", "latin_12c_k36", b36)
                push_reg_sample("la", b29, b36)

    n_py_books = 0
    for fp in sorted(glob.glob(os.path.join(PRIV_ROOT, "corpus_raw", "*chinese*.txt"))):
        raw = strip_gutenberg_boilerplate(open(fp, "r", encoding="utf-8", errors="ignore").read())
        b29, b36 = chinese_to_wordcompound_pinyin_gp29_and_gp36(raw)
        fn = os.path.basename(fp)
        if len(b29) >= 160:
            n_py_books += 1
            add29(f"pinyin_wc:{fn}", "pinyin_12c", b29)
            add29(f"pinyin_wc:{fn}:REV", "pinyin_12c_rev", b29[::-1])
            add36(f"pinyin_wc:{fn}:K36", "pinyin_12c_k36", b36)
            push_reg_sample("pinyin", b29, b36)

    priv_bin_p = os.path.join(PRIV_ROOT, "private_gp29.bin")
    priv_idx_p = os.path.join(PRIV_ROOT, "private_index.json")
    if os.path.isfile(priv_bin_p) and os.path.isfile(priv_idx_p):
        pblob = open(priv_bin_p, "rb").read()
        pidx = json.load(open(priv_idx_p, "r", encoding="utf-8"))
        for st in pidx["streams"]:
            if st["category"] in ("sutra_koan", "east_asian_rare", "hermetic_rare"):
                sb = pblob[st["offset"] : st["offset"] + st["length"]]
                add29("priv:" + st["name"], st["category"], sb)
                if "pinyin" in st["name"].lower() and len(reg_samples29["pinyin"]) < 2_500_000:
                    reg_samples29["pinyin"].extend(sb[:200_000])

    open(gp29_bin, "wb").write(b"".join(chunks29))
    open(gp36_bin, "wb").write(b"".join(chunks36))

    def fit_markov_pow(buf: bytes, A: int):
        if len(buf) < 500:
            buf = bytes(reg_samples29["en"][:500_000])
        seq = np.frombuffer(buf, dtype=np.uint8)
        seq = seq[seq < A].astype(np.int64)
        c1 = np.bincount(seq, minlength=A).astype(np.float64) + 1.0
        u = np.log(c1 / c1.sum()).astype(np.float32)
        k2 = seq[:-1] * A + seq[1:]
        c2 = np.bincount(k2, minlength=A * A).astype(np.float64).reshape(A, A) + 0.5
        p_cond = c2 / c2.sum(axis=1, keepdims=True)
        p_unig = (c1 / c1.sum())[None, :]
        pows = []
        cur = p_cond.copy()
        for _ in range(5):
            pows.append(np.log(np.maximum(cur, 1e-9) / np.maximum(p_unig, 1e-9)).astype(np.float32))
            cur = cur @ p_cond
        return u, np.stack(pows, axis=0)

    prof_dict = {}
    for ri, rk in enumerate(("en", "pinyin", "de", "la")):
        u29, b29 = fit_markov_pow(bytes(reg_samples29[rk]), 29)
        u30, b30 = fit_markov_pow(bytes(reg_samples30[rk]), 30)
        prof_dict[f"u29_{ri}"] = u29
        prof_dict[f"b29_{ri}"] = b29
        prof_dict[f"u30_{ri}"] = u30
        prof_dict[f"b30_{ri}"] = b30
    np.savez(prof_npy, **prof_dict)

    summary = {
        "gp29_bin": gp29_bin,
        "gp36_bin": gp36_bin,
        "profiles_npz": prof_npy,
        "cicada_standard_books_loaded": n_cicada_books,
        "german_books_loaded": n_de_books,
        "latin_verified_books_loaded": n_la_books,
        "pinyin_wordcompound_books_loaded": n_py_books,
        "gp29_num_streams": len(streams29),
        "gp29_total_runes": sum(s["length"] for s in streams29),
        "gp36_num_streams": len(streams36),
        "gp36_total_symbols": sum(s["length"] for s in streams36),
        "build_elapsed_sec": round(time.time() - t0, 2),
        "streams29": streams29,
        "streams36": streams36,
    }
    json.dump(summary, open(meta_json, "w", encoding="utf-8"), indent=2)
    return summary
