"""Track 1A (Project Cicada Catcher Phase 1 — Strictly Private Non-Git Workspace):
Harvests all local rare-texts, East-Asian / Sanskrit / Buddhist / Zen Koan / Daozang / Qimen / Wujing
corpora and the 222-volume esoteric/Hermetic archive, converts Classical Chinese into BOTH toneless
Hanyu Pinyin AND standard Giles-1912 Wade-Giles GP-29 streams (alongside Sanskrit IAST, Japanese Romaji,
Latin, and English), and packs a high-speed mmap-ready binary index (`private_gp29.bin` + `private_index.json`).
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import zipfile

from pypinyin import Style, lazy_pinyin

PRIV = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PRIV, "corpus_raw")
SCRATCH = os.path.abspath(os.path.join(PRIV, ".."))
LP_ROOT = os.path.join(SCRATCH, "liber-primus-war-room", "cicada3301", "liber-primus")
C20_DIR = os.path.join(SCRATCH, "liber-primus-war-room", "c20_32core")

sys.path.insert(0, os.path.join(LP_ROOT, "analysis", "campaign18_skip"))
import skipdecode as sk  # noqa: E402

os.makedirs(RAW_DIR, exist_ok=True)

# Complete deterministic Hanyu Pinyin -> Wade-Giles conversion rules (letters-only folded for GP-29)
PY_TO_WG_EXACT = {
    "zhi": "chih", "chi": "chih", "shi": "shih", "ri": "jih",
    "zi": "tzu", "ci": "tzu", "si": "ssu",
    "ju": "chu", "qu": "chu", "xu": "hsu",
    "jue": "chueh", "que": "chueh", "xue": "hsueh", "yue": "yueh",
    "juan": "chuan", "quan": "chuan", "xuan": "hsuan", "yuan": "yuan",
    "jun": "chun", "qun": "chun", "xun": "hsun", "yun": "yun",
    "jiong": "chiung", "qiong": "chiung", "xiong": "hsiung", "yong": "yung",
    "yan": "yen", "ye": "yeh", "yi": "i", "you": "yu", "wu": "wu", "yu": "yu",
    "er": "erh", "ran": "jan", "rang": "jang", "rao": "jao", "re": "je",
    "ren": "jen", "reng": "jeng", "rong": "jung", "rou": "jou",
    "ru": "ju", "rua": "jua", "ruan": "juan", "rui": "jui", "run": "jun", "ruo": "jo",
}


def pinyin_syllable_to_wadegiles(syl: str) -> str:
    s = syl.lower().replace("ü", "v")
    if not s.isalpha():
        return ""
    if s in PY_TO_WG_EXACT:
        return PY_TO_WG_EXACT[s]
    # Initial consonant mapping
    for py_ini, wg_ini in [
        ("zh", "ch"), ("ch", "ch"), ("sh", "sh"),
        ("b", "p"), ("p", "p"), ("d", "t"), ("t", "t"),
        ("g", "k"), ("k", "k"), ("j", "ch"), ("q", "ch"), ("x", "hs"),
        ("z", "ts"), ("c", "ts"), ("r", "j"),
    ]:
        if s.startswith(py_ini):
            fin = s[len(py_ini):]
            ini = wg_ini
            break
    else:
        ini, fin = "", s
    # Final rime mapping
    fin_map = {
        "ong": "ung", "iong": "iung", "ian": "ien", "ie": "ieh",
        "ue": "ueh", "ve": "ueh", "uo": "o", "ui": "uei", "iu": "iu",
        "un": "un", "v": "u",
    }
    if fin == "e" and ini in ("k", "h", "ts", "ch", "sh", ""):
        fin = "o" if ini in ("k", "h") else "e"
    else:
        fin = fin_map.get(fin, fin)
    return ini + fin


def ascii_fold_to_gp29(text: str) -> bytes:
    """Strip diacritics (IAST/Pali/Romaji/Latin macrons & dots) via NFKD and map greedy GP-29."""
    norm = unicodedata.normalize("NFKD", text)
    letters = "".join(ch for ch in norm if "A" <= ch <= "Z" or "a" <= ch <= "z")
    if not letters:
        return b""
    return bytes(sk.eng_to_idx(letters))


def chinese_to_pinyin_and_wg_gp29(text: str) -> tuple[bytes, bytes]:
    cjk_chars = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    if len(cjk_chars) < 40:
        return b"", b""
    syls = lazy_pinyin(cjk_chars, style=Style.NORMAL, errors="ignore")
    clean_py = [re.sub(r"[^a-z]", "", s.lower().replace("ü", "u")) for s in syls]
    clean_py = [s for s in clean_py if s]
    wg_syls = [pinyin_syllable_to_wadegiles(s) for s in clean_py]
    py_bytes = bytes(sk.eng_to_idx("".join(clean_py))) if clean_py else b""
    wg_bytes = bytes(sk.eng_to_idx("".join(wg_syls))) if wg_syls else b""
    return py_bytes, wg_bytes


def fetch_github_zipball(repo_slug: str, tag_name: str) -> str:
    dest_dir = os.path.join(RAW_DIR, tag_name)
    if os.path.isdir(dest_dir) and os.listdir(dest_dir):
        return dest_dir
    os.makedirs(dest_dir, exist_ok=True)
    print(f"[Harvest] Fetching GitHub zipball {repo_slug} (zero .git)...", flush=True)
    data = subprocess.check_output(["gh", "api", f"repos/{repo_slug}/zipball"])
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest_dir)
    return dest_dir


def fetch_gutenberg_txt(gid: int, name: str) -> str | None:
    out_p = os.path.join(RAW_DIR, f"pg{gid}_{name}.txt")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 500:
        return out_p
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_bin:
        return None
    urls = [
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
    ]
    for url in urls:
        r = subprocess.run([curl_bin, "-fsSL", "--max-time", "20", "-o", out_p, url])
        if r.returncode == 0 and os.path.exists(out_p) and os.path.getsize(out_p) > 500:
            return out_p
    if os.path.exists(out_p):
        os.remove(out_p)
    return None


# Embedded canonical scriptures (Sanskrit IAST, Classical Chinese, Sino-Japanese Romaji, Latin Tabula Smaragdina)
EMBEDDED_CANONICAL_TEXTS = {
    "sutra:heart_sutra_sanskrit_iast": """
        Om namo bhagavatyai aryaprajnaparamitayai. Aryavalokitesvaro bodhisattvo gambhiram
        prajnaparamitacaryam caramano vyavalokayati sma: panca skandhas tams ca svabhavasunyan
        pasyati sma. Iha Sariputra rupam sunyata sunyataiva rupam, rupam na prthak sunyata
        sunyataya na prthag rupam, yad rupam sa sunyata ya sunyata tad rupam; evam eva
        vedanasamjnasamskaravijnanam. Iha Sariputra sarvadharmah sunyatalaksanah anutpanna
        aniruddha amala avimala anuna aparipurnah. Tasmac Chariputra sunyatayam na rupam na
        vedana na samjna na samskarah na vijnanam. Na caksuh srotraghranajihvakayamanamsi.
        Na rupasabdagandharasasparsavyadharmah. Na caksurdhatur yavan na manovijnanadhatuh.
        Na avidya na avidyaksayo yavan na jaramaranam na jaramaranaksayah. Na duhkhasamudayanirodhamarga.
        Na jnanam, na praptir na apraptih. Tasmac Chariputra apraptitvad bodhisattvasya
        prajnaparamitam asritya viharaty acittavaranah. Cittavarananastitvad atrasto
        viparyasatikranto nisthanirvanah. Tryadhvavyavasthitah sarvabuddhah prajnaparamitam
        asrityanuttaram samyaksambodhim abhisambuddhah. Tasmaj jnatavyam: prajnaparamita
        mahamantro mahavidyamantro 'nuttaramantro 'samasamamantrah, sarvaduhkhaprasamanah,
        satyam amithyatvat. Prajnaparamitayam ukto mantrah. Tadyatha: Gate gate paragate
        parasamgate bodhi svaha. Iti prajnaparamitahrdayam samaptam.
    """,
    "sutra:heart_sutra_xuanzang_chinese": """
        般若波羅蜜多心經。觀自在菩薩，行深般若波羅蜜多時，照見五蘊皆空，度一切苦厄。舍利子，色不異空，空不異色，
        色即是空，空即是色，受想行識，亦復如是。舍利子，是諸法空相，不生不滅，不垢不淨，不增不減。是故空中無色，
        無受想行識，無眼耳鼻舌身意，無色聲香味觸法，無眼界，乃至無意識界，無無明，亦無無明盡，乃至無老死，
        亦無老死盡。無苦集滅道，無智亦無得，以無所得故。菩提薩埵，依般若波羅蜜多故，心無罣礙，無罣礙故，無有恐怖，
        遠離顛倒夢想，究竟涅槃。三世諸佛，依般若波羅蜜多故，得阿耨多羅三藐三菩提。故知般若波羅蜜多，是大神咒，
        是大明咒，是無上咒，是無等等咒，能除一切苦，真實不虛。故說般若波羅蜜多咒，即說咒曰：揭諦揭諦，波羅揭諦，
        波羅僧揭諦，菩提薩婆訶。
    """,
    "sutra:heart_sutra_japanese_romaji": """
        Maka Hannya Haramitta Shingyo. Kanjizai Bosatsu gyo jin hannya haramitta ji, shoken
        go on kai ku, do issai ku yaku. Sharishi, shiki fu i ku, ku fu i shiki, shiki soku ze ku,
        ku soku ze shiki. Ju so gyo shiki yaku bu nyo ze. Sharishi, ze sho ho ku so, fu sho fu metsu,
        fu ku fu jo, fu zo fu gen. Ze ko ku chu mu shiki, mu ju so gyo shiki, mu gen ni bi zetsu shin i,
        mu shiki sho ko mi soku ho, mu gen kai nai shi mu i shiki kai, mu mu myo yaku mu mu myo jin,
        nai shi mu ro shi yaku mu ro shi jin, mu ku shu metsu do, mu chi yaku mu toku, i mu sho toku ko.
        Bodaisatta e hannya haramitta ko, shin mu ke ge, mu ke ge ko, mu u ku fu, on ri issai ten do mu so,
        ku gyo nehan. San ze sho butsu e hannya haramitta ko, toku anokutara sanmyaku sanbodai.
        Ko chi hannya haramitta, ze dai jin shu, ze dai myo shu, ze mu jo shu, ze mu to do shu,
        no jo issai ku, shin jitsu fu ko. Ko setsu hannya haramitta shu, soku setsu shu watsu:
        Gya tei gya tei, hara gya tei, haraso gya tei, boji sowa ka. Hannya Shingyo.
    """,
    "sutra:heart_sutra_max_muller_en": """
        Adoration to the Omniscient! The venerable Bodhisattva Avalokitesvara, performing his study
        in the deep Prajnaparamita, thought thus: There are the five Skandhas, and these he considered
        as by their nature empty. O Sariputra, form here is emptiness, and emptiness indeed is form.
        Emptiness is not different from form, form is not different from emptiness; what is form that
        is emptiness, what is emptiness that is form. The same applies to perception, name, conception,
        and knowledge. Here, O Sariputra, all things have the character of emptiness, they have no
        beginning, no end, they are faultless and not faultless, they are not imperfect and not perfect.
        Therefore, O Sariputra, in this emptiness there is no form, no perception, no name, no concepts,
        no knowledge. No eye, ear, nose, tongue, body, mind. No form, sound, smell, taste, touch, objects.
        There is no decay and death, there is no knowledge, noelligence, no attainment. Therefore,
        because there is no attainment in the mind of the Bodhisattva who dwells depending on the
        Prajnaparamita, there are no obstacles; and having no obstacles in his mind, he does not tremble,
        he has overcome all illusion and reaches final Nirvana. Gate gate paragate parasamgate bodhi svaha.
    """,
    "hermetica:tabula_smaragdina_latin_and_newton": """
        Verum sine mendacio, certum et verissimum: Quod est inferius est sicut quod est superius,
        et quod est superius est sicut quod est inferius, ad perpetranda miracula rei unius.
        Et sicut res omnes fuerunt ab uno, meditatione unius, sic omnes res natae ab hac una re,
        adaptatione. Pater eius est Sol, mater eius est Luna. Portavit illud ventus in ventre suo;
        nutrix eius terra est. Pater omnis telesmi totius mundi est hic. Vis eius integra est
        si versa fuerit in terram. Separabis terram ab igne, subtile a spisso, suaviter cum magno
        ingenio. Ascendit a terra in coelum, iterumque descendit in terram, et recipit vim superiorum
        et inferiorum. Sic habebis gloriam totius mundi. Ideo fugiet a te omnis obscuritas.
        Tis true without lying, certain and most true. That which is below is like that which is above
        and that which is above is like that which is below to do the miracles of one only thing.
        And as all things have been and arose from one by the mediation of one: so all things have
        their birth from this one thing by adaptation. The Sun is its father, the moon its mother,
        the wind hath carried it in its belly, the earth is its nurse. The father of all perfection
        in the whole world is here. Its force or power is entire if it be converted into earth.
    """,
    "daozang:yinfujing_and_qingjingjing_chinese": """
        黃帝陰符經。觀天之道，執天之行，盡矣。故天有五賊，見之者昌。五賊在心，施行於天。宇宙在乎手，萬化生乎身。
        天性，人也；人心，機也。立天之道，以定人也。天發殺機，移星易宿；地發殺機，龍蛇起陸；人發殺機，天地反覆；
        天人合發，萬變定基。性有巧拙，可以伏藏。九竅之邪，在乎三要，可以動靜。火生於木，禍發必剋；姦生於國，時動必潰。
        知之修鍊，謂之聖人。天生天殺，道之理也。天地，萬物之盜；萬物，人之盜；人，萬物之盜。三盜既宜，三才既安。
        太上老君說常清靜經。老君曰：大道無形，生育天地；大道無情，運行日月；大道無名，長養萬物；吾不知其名，強名曰道。
        夫道者：有清有濁，有動有靜；天清地濁，天動地靜。男清女濁，男動女靜。降本流末，而生萬物。清者濁之源，動者靜之基。
        人能常清靜，天地悉皆歸。夫人神好清，而心擾之；人心好靜，而慾牽之。常能遣其慾，而心自靜，澄其心而神自清。
    """,
}

GUTENBERG_HARVEST = [
    (23938, "diamond_sutra_chinese"),
    (64992, "diamond_sutra_gemmell_en"),
    (25202, "wumenguan_mumonkan_chinese"),
    (25285, "biyanlu_blue_cliff_chinese"),
    (7337, "taoteching_chinese"),
    (7356, "zhuangzi_chinese"),
    (25501, "iching_zhouyi_chinese"),
    (12407, "suntzu_bingfa_chinese"),
    (132, "suntzu_art_of_war_giles_en"),
    (24041, "liutao_wujing_chinese"),
    (24048, "sanshiliuji_chinese"),
    (24050, "huangdi_yinfujing_chinese"),
    (25245, "baopuzi_daozang_chinese"),
    (24112, "huainanzi_chinese"),
    (19814, "bruno_de_la_causa"),
    (19815, "bruno_cena_de_le_ceneri"),
    (19816, "bruno_infinito_universo"),
    (19817, "bruno_spaccio_bestia"),
    (19818, "bruno_cabala_pegaseo"),
    (38789, "bruno_de_umbris_idearum_latin"),
    (43548, "westcott_sefer_yetzirah_en"),
    (14751, "mathers_kabbalah_unveiled_en"),
    (13726, "key_of_solomon_mathers_en"),
    (46867, "mead_corpus_hermeticum_v1"),
    (46868, "mead_corpus_hermeticum_v3"),
    (26073, "dee_monas_euclid_preface"),
]


def main():
    t0 = time.time()
    streams: list[tuple[str, str, bytes]] = []

    def add_stream(name: str, category: str, gp_bytes: bytes):
        if len(gp_bytes) < 120:
            return
        streams.append((name, category, gp_bytes))
        # Also include reversed keystream for key treatises < 200k runes (Cicada LP1 tested reversed streams!)
        if len(gp_bytes) <= 200000 and category in ("east_asian_rare", "sutra_koan", "hermetic_rare"):
            streams.append((name + ":REV", category, gp_bytes[::-1]))

    def ingest_text(label: str, category: str, txt: str):
        gp_lat = ascii_fold_to_gp29(txt)
        if len(gp_lat) >= 120:
            add_stream(label + ":LAT", category, gp_lat)
        py_b, wg_b = chinese_to_pinyin_and_wg_gp29(txt)
        if len(py_b) >= 120:
            add_stream(label + ":PINYIN", category, py_b)
        if len(wg_b) >= 120:
            add_stream(label + ":WADEGILES", category, wg_b)

    # 1. Embedded canonical scriptures
    for k, txt in EMBEDDED_CANONICAL_TEXTS.items():
        cat = "sutra_koan" if k.startswith(("sutra:", "daozang:")) else "hermetic_rare"
        ingest_text(k, cat, txt)

    # 2. Local GitHub zipballs (zero .git!)
    for slug, tag in [
        ("y22t19053/open-silkroad-eastasian-rare-texts", "open_silkroad_v1_5"),
        ("y22t19053/wellcome-ms3563-decipherment", "wellcome_ms3563"),
        ("y22t19053/xuannu-qimen-somatic-origins-2026", "xuannu_qimen_2026"),
    ]:
        try:
            d = fetch_github_zipball(slug, tag)
            chunks = []
            for root, _, files in os.walk(d):
                for fn in sorted(files):
                    if fn.endswith((".md", ".txt", ".tex", ".csv", ".tsv", ".json", ".html")):
                        fp = os.path.join(root, fn)
                        if os.path.getsize(fp) <= 3_000_000:
                            chunks.append(open(fp, "r", encoding="utf-8", errors="ignore").read())
            if chunks:
                ingest_text(f"private_repo:{tag}", "east_asian_rare", "\n".join(chunks))
        except Exception as e:
            print(f"  [WARN] {slug}: {e}", flush=True)

    # 3. Local Read-Only SSOT manuscripts (Qimen Tongzong, Wujing Zongyao, Shuishu)
    ro_paths = [
        ("ssot:qimen_tongzong_rb00023161", r"<LOCAL_PATH>"),
        ("ssot:qimen_astrolabe_spec", r"<LOCAL_PATH>"),
        ("ssot:xuannu_local_bundle", os.path.join(SCRATCH, "xuannu-deploy-workspace", "TASK_05_XUANNU_ONE_SHOT_DEPLOY_RAW.md")),
    ]
    for label, p in ro_paths:
        if os.path.exists(p):
            ingest_text(label, "east_asian_rare", open(p, "r", encoding="utf-8", errors="ignore").read())

    three_ref = os.path.join(SCRATCH, "cyphersolver-war-room", "three_front_ref", "extracted")
    if os.path.isdir(three_ref):
        buf = []
        for fn in sorted(os.listdir(three_ref)):
            if fn.endswith((".tex", ".md", ".txt", ".py")):
                buf.append(open(os.path.join(three_ref, fn), "r", encoding="utf-8", errors="ignore").read())
        if buf:
            ingest_text("ssot:wujing_zongyao_and_classical_iroha", "east_asian_rare", "\n".join(buf))

    shuishu_cat = os.path.join(SCRATCH, "shuishu-unicode-attestation-2026", "catalog")
    if os.path.isdir(shuishu_cat):
        buf = []
        for fn in sorted(os.listdir(shuishu_cat)):
            fp = os.path.join(shuishu_cat, fn)
            if os.path.isfile(fp) and os.path.getsize(fp) <= 4_000_000:
                buf.append(open(fp, "r", encoding="utf-8", errors="ignore").read())
        if buf:
            ingest_text("ssot:shuishu_eap143_eap460", "east_asian_rare", "\n".join(buf))

    # 4. Public-domain Buddhist, Zen Koan, Daozang, & Renaissance Hermetic harvest
    for gid, gname in GUTENBERG_HARVEST:
        fp = fetch_gutenberg_txt(gid, gname)
        if fp:
            cat = "sutra_koan" if any(x in gname for x in ("sutra", "mumonkan", "blue_cliff", "taote", "zhuang", "iching", "suntzu", "liutao", "sanshi", "yinfu", "baopu", "huainan")) else "hermetic_rare"
            ingest_text(f"harvest:{gname}", cat, open(fp, "r", encoding="utf-8", errors="ignore").read())

    # 5. Append all 222 esoteric/Hermetic/Norse/Vedic volumes from c20_32core (read-only!)
    for idx_fn, bin_fn in [
        ("running_keys_index.json", "running_keys_gp.bin"),
        ("running_keys_wave2_index.json", "running_keys_wave2_gp.bin"),
        ("running_keys_wave2c_index.json", "running_keys_wave2c_gp.bin"),
    ]:
        ip = os.path.join(C20_DIR, idx_fn)
        bp = os.path.join(C20_DIR, bin_fn)
        if os.path.exists(ip) and os.path.exists(bp):
            meta = json.load(open(ip, "r", encoding="utf-8"))
            blob = open(bp, "rb").read()
            for entry in meta:
                off, ln = int(entry["offset"]), int(entry["length"])
                streams.append((entry["name"], "esoteric_222_archive", blob[off : off + ln]))

    # Write unified flat GP-29 binary (64-byte aligned, 0xFF sentinel separator) + JSON index
    out_bin = os.path.join(PRIV, "private_gp29.bin")
    out_idx = os.path.join(PRIV, "private_index.json")
    index_rows = []
    cur_off = 0
    cat_counts: dict[str, int] = {}
    cat_runes: dict[str, int] = {}

    with open(out_bin, "wb") as fout:
        for sname, scat, sb in streams:
            L = len(sb)
            fout.write(sb)
            pad = 64 - (L % 64)
            fout.write(b"\xff" * pad)
            index_rows.append({"name": sname, "category": scat, "offset": cur_off, "length": L})
            cur_off += L + pad
            cat_counts[scat] = cat_counts.get(scat, 0) + 1
            cat_runes[scat] = cat_runes.get(scat, 0) + L

    summary = {
        "total_streams": len(index_rows),
        "total_gp29_runes": sum(r["length"] for r in index_rows),
        "total_bin_bytes": cur_off,
        "by_category_streams": cat_counts,
        "by_category_runes": cat_runes,
        "elapsed_sec": round(time.time() - t0, 2),
        "streams": index_rows,
    }
    with open(out_idx, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[TRACK-1A-CORPUS-READY] {summary['total_streams']} GP-29 streams | {summary['total_gp29_runes']:,} total runes in {summary['elapsed_sec']}s", flush=True)
    for c, n_s in sorted(cat_counts.items()):
        print(f"  - {c:22s}: {n_s:3d} streams ({cat_runes[c]:>11,} runes)", flush=True)


if __name__ == "__main__":
    main()
