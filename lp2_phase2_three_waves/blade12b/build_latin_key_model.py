"""Build 100%-verified pure Latin ModelBundle (`v5_latin_clean.bin`) for Blade-2 Tier D & LP2 Latin.

Queries Gutendex (`?languages=la`) + Project Gutenberg `browse/languages/la`, verifies `Language: Latin`
in every eBook header, and STRICTLY EXCLUDES all Virgil / Vergilius / Aeneid texts so `dev-tier D`
(`virgil_aeneid_latin.txt`) and `sealed Tier D` remain 100% zero-overlap blind tests.
"""
import json
import os
import re
import shutil
import subprocess
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(PRIV_ROOT, "corpus_raw")
LAT_DIR = os.path.join(HERE, "latin_corpus_verified")
os.makedirs(LAT_DIR, exist_ok=True)

BUILD_LM_EXE = r"<LOCAL_PATH>"

FORBIDDEN_SUBSTR = ("virgil", "vergil", "aeneid", "aeneis", "bucolica", "georgica")


def fetch_verified_latin_gids(target_books: int = 22) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = [(218, "caesar_de_bello_gallico")]
    seen = {218}
    url = "https://gutendex.com/books?languages=la"
    for _ in range(3):
        if len(found) >= target_books or not url:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            for bk in data.get("results", []):
                gid = int(bk["id"])
                title = bk.get("title", "")
                authors = " ".join(a.get("name", "") for a in bk.get("authors", []))
                comb = (title + " " + authors).lower()
                if any(fb in comb for fb in FORBIDDEN_SUBSTR):
                    continue
                if gid not in seen:
                    seen.add(gid)
                    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:36] or f"lat_{gid}"
                    found.append((gid, slug))
                    if len(found) >= target_books:
                        break
            url = data.get("next")
        except Exception as e:
            print("[LatinFetch] Gutendex warning:", e, flush=True)
            break

    if len(found) < 10:
        # Fallback: parse Gutenberg browse/languages/la directly
        try:
            req = urllib.request.Request("https://www.gutenberg.org/browse/languages/la", headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", errors="ignore")
            for m in re.finditer(r'/ebooks/(\d+)">([^<]+)</a>', html):
                gid = int(m.group(1))
                title = m.group(2)
                if any(fb in title.lower() for fb in FORBIDDEN_SUBSTR):
                    continue
                if gid not in seen:
                    seen.add(gid)
                    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:36]
                    found.append((gid, slug))
                    if len(found) >= target_books:
                        break
        except Exception as e:
            print("[LatinFetch] Gutenberg browse warning:", e, flush=True)
    return found


def download_and_verify_latin(gid: int, slug: str) -> str | None:
    out_p = os.path.join(LAT_DIR, f"pg{gid}_{slug}.txt")
    if os.path.isfile(out_p) and os.path.getsize(out_p) > 8000:
        return out_p
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_bin:
        return None
    for url in (
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
    ):
        r = subprocess.run([curl_bin, "-fsSL", "--max-time", "15", "-o", out_p, url])
        if r.returncode == 0 and os.path.isfile(out_p) and os.path.getsize(out_p) > 8000:
            raw = open(out_p, "r", encoding="utf-8", errors="ignore").read()
            hdr = raw[:3500]
            if "Language: Latin" in hdr and not any(fb in hdr.lower() for fb in FORBIDDEN_SUBSTR):
                return out_p
    if os.path.isfile(out_p):
        os.remove(out_p)
    return None


def main():
    # Clean wrong guessed files from corpus_raw
    for bad_gid in (12841, 17417, 22202, 3296, 7700, 830):
        for fn in os.listdir(RAW_DIR):
            if fn.startswith(f"pg{bad_gid}_"):
                os.remove(os.path.join(RAW_DIR, fn))

    cands = fetch_verified_latin_gids(target_books=24)
    verified_files = []
    tot_bytes = 0
    for gid, slug in cands:
        p = download_and_verify_latin(gid, slug)
        if p:
            sz = os.path.getsize(p)
            verified_files.append(p)
            tot_bytes += sz
            print(f"[VerifiedLatin {len(verified_files):2d}] pg{gid:<6d} ({sz:9,d} B) {slug}", flush=True)

    assert len(verified_files) >= 6, f"Too few verified Latin books: {len(verified_files)}"
    print(f"[VerifiedLatin] Total pure Latin corpus: {len(verified_files)} books, {tot_bytes:,} bytes", flush=True)

    list_txt = os.path.join(HERE, "latin_train_files.txt")
    out_bin = os.path.join(HERE, "v5_latin_clean.bin")
    with open(list_txt, "w", encoding="utf-8") as f:
        for p in verified_files:
            f.write(p + "\n")

    subprocess.run([BUILD_LM_EXE, list_txt, out_bin], check=True)
    print(f"PURE_LATIN_MODEL_READY: {out_bin} ({os.path.getsize(out_bin):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
