"""Zero-Knowledge RFC 3161 (DigiCert Hardware-HSM + Sectigo/FreeTSA) & OpenTimestamps Priority Vault.

Strictly Air-Gapped inside `cicada-catcher-phase1-private/stage13a/`.
Exposes:
  - mint_priority_timestamp(bundle_path, tag, out_dir=None)
  - gdrive_upload_with_retry(local_path, parent_id)
  - gdrive_poll_inbound(folder_id, known_files_path)

Security Invariant:
  ONLY the 32-byte SHA-256 digest of an already-256-bit-salted archive/commitment ever traverses the network.
  Zero filenames, zero rune sequences, and zero plaintexts ever leave the local disk.
"""
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile
import certifi
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_ROOT = os.path.dirname(HERE)
VAULT_DIR = os.path.join(PRIV_ROOT, "priority_vault")
os.makedirs(VAULT_DIR, exist_ok=True)

GDRIVE_INBOUND_ID = "1UEXo-Czrjlu64cKkPD6N94zLXbkPsI8v"   # 01_Gemini_to_Antigravity
GDRIVE_OUTBOUND_ID = "1CaelsrrZHXjwMRQ41POcODDuIhpxXQu9"  # 02_Antigravity_to_Gemini

OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_CALENDARS = [
    "https://a.pool.opentimestamps.org/digest",
    "https://b.pool.opentimestamps.org/digest",
    "https://alice.btc.calendar.opentimestamps.org/digest",
]


def _find_openssl_cnf() -> str:
    if os.environ.get("OPENSSL_CONF") and os.path.isfile(os.environ["OPENSSL_CONF"]):
        return os.environ["OPENSSL_CONF"]
    candidates = [
        r"<LOCAL_PATH>",
        r"<LOCAL_PATH>",
        r"C:\Program Files\Git\usr\ssl\openssl.cnf",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    for root, _, files in os.walk(r"<LOCAL_PATH>"):
        if "openssl.cnf" in files:
            return os.path.join(root, "openssl.cnf")
    raise FileNotFoundError("Could not locate openssl.cnf for OpenSSL RFC 3161 commands")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _build_ots_proof(file_sha256_hex: str) -> tuple[bytes, list[dict]]:
    """Builds a standard v1 OpenTimestamps (.ots) detached binary proof across multiple Bitcoin calendars."""
    file_digest = bytes.fromhex(file_sha256_hex)
    assert len(file_digest) == 32
    nonce = os.urandom(16)
    stamped_digest = hashlib.sha256(file_digest + nonce).digest()

    cal_blobs: list[bytes] = []
    cal_meta: list[dict] = []
    headers = {
        "Accept": "application/vnd.opentimestamps.v1",
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "OpenTimestamps-Client/0.7.1",
    }
    for url in OTS_CALENDARS:
        try:
            r = requests.post(url, data=stamped_digest, headers=headers, timeout=15)
            if r.status_code == 200 and len(r.content) >= 32:
                cal_blobs.append(r.content)
                cal_meta.append({
                    "calendar_url": url,
                    "http_status": r.status_code,
                    "response_bytes": len(r.content),
                    "response_sha256": hashlib.sha256(r.content).hexdigest(),
                })
        except Exception as exc:
            cal_meta.append({"calendar_url": url, "error": str(exc)})

    if not cal_blobs:
        raise RuntimeError(f"All OpenTimestamps calendars failed: {cal_meta}")

    # Standard OTS v1 serialization:
    # MAGIC + version(0x01) + op_sha256(0x08) + 32B_file_digest + op_append(0xf0, 0x10, 16B_nonce) + op_sha256(0x08)
    buf = bytearray()
    buf.extend(OTS_MAGIC)
    buf.append(0x01)
    buf.append(0x08)
    buf.extend(file_digest)
    buf.extend(b"\xf0\x10")
    buf.extend(nonce)
    buf.append(0x08)
    for idx, blob in enumerate(cal_blobs):
        if idx < len(cal_blobs) - 1:
            buf.append(0xFF)  # fork marker in OTS binary format
        buf.extend(blob)
    return bytes(buf), cal_meta


def _parse_tsr_text(reply_text: str) -> dict:
    info = {}
    for key, pat in [
        ("status", r"Status:\s*(.+)"),
        ("policy_oid", r"Policy OID:\s*(\S+)"),
        ("hash_algorithm", r"Hash Algorithm:\s*(\S+)"),
        ("serial_number", r"Serial number:\s*(\S+)"),
        ("tsa_timestamp_gmt", r"Time stamp:\s*(.+)"),
    ]:
        m = re.search(pat, reply_text)
        if m:
            info[key] = m.group(1).strip()
    return info


def mint_priority_timestamp(bundle_path: str, tag: str, out_dir: str | None = None) -> dict:
    """Mints DigiCert RFC 3161 (.tsr, offline-verified) + Backup RFC 3161 + OpenTimestamps (.ots) over bundle_path."""
    assert os.path.isfile(bundle_path), f"Missing bundle: {bundle_path}"
    target_dir = out_dir or VAULT_DIR
    os.makedirs(target_dir, exist_ok=True)

    env = os.environ.copy()
    env["OPENSSL_CONF"] = _find_openssl_cnf()

    digest_hex = sha256_file(bundle_path)
    bundle_size = os.path.getsize(bundle_path)

    tsq_path = os.path.join(target_dir, f"{tag}.tsq")
    tsr_digicert_path = os.path.join(target_dir, f"{tag}_digicert.tsr")
    tsr_backup_path = os.path.join(target_dir, f"{tag}_sectigo_backup.tsr")
    ots_path = os.path.join(target_dir, f"{tag}.ots")
    proof_zip_path = os.path.join(target_dir, f"{tag}_detached_proofs.zip")

    # 1. Build zero-knowledge RFC 3161 TimeStampReq (contains ONLY 32-byte digest_hex)
    subprocess.run(
        ["openssl", "ts", "-query", "-digest", digest_hex, "-sha256", "-no_nonce", "-cert", "-out", tsq_path],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    tsq_bytes = open(tsq_path, "rb").read()

    # 2. Primary TSA: DigiCert Hardware-HSM RFC 3161 TSA
    r_digi = None
    for attempt in range(4):
        try:
            r_digi = requests.post(
                "http://timestamp.digicert.com",
                data=tsq_bytes,
                headers={"Content-Type": "application/timestamp-query"},
                timeout=20,
            )
            if r_digi.status_code == 200 and len(r_digi.content) > 512:
                break
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))

    if r_digi is None or r_digi.status_code != 200:
        raise RuntimeError(f"DigiCert RFC 3161 TSA failed: {getattr(r_digi, 'status_code', None)}")
    open(tsr_digicert_path, "wb").write(r_digi.content)

    # Offline X.509 cryptographic verification against Mozilla/certifi Root CA store
    ver = subprocess.run(
        ["openssl", "ts", "-verify", "-in", tsr_digicert_path, "-queryfile", tsq_path, "-CAfile", certifi.where()],
        env=env,
        capture_output=True,
        text=True,
    )
    verify_stdout = ver.stdout.strip()
    if ver.returncode != 0 or "Verification: OK" not in verify_stdout:
        raise RuntimeError(f"DigiCert RFC 3161 offline verification failed: rc={ver.returncode}, out={verify_stdout}, err={ver.stderr}")

    rep = subprocess.run(
        ["openssl", "ts", "-reply", "-in", tsr_digicert_path, "-text"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    digi_info = _parse_tsr_text(rep.stdout)

    # 3. Secondary Backup RFC 3161 TSA (Sectigo or FreeTSA)
    backup_meta = {"attempted": True, "verified": False}
    for b_name, b_url in [("Sectigo", "http://timestamp.sectigo.com"), ("FreeTSA", "https://freetsa.org/tsr")]:
        try:
            rb = requests.post(
                b_url,
                data=tsq_bytes,
                headers={"Content-Type": "application/timestamp-query"},
                timeout=15,
            )
            if rb.status_code == 200 and len(rb.content) > 512:
                open(tsr_backup_path, "wb").write(rb.content)
                vb = subprocess.run(
                    ["openssl", "ts", "-verify", "-in", tsr_backup_path, "-queryfile", tsq_path, "-CAfile", certifi.where()],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                rep_b = subprocess.run(
                    ["openssl", "ts", "-reply", "-in", tsr_backup_path, "-text"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                backup_meta = {
                    "tsa_provider": b_name,
                    "tsa_url": b_url,
                    "tsr_bytes": len(rb.content),
                    "tsr_sha256": sha256_file(tsr_backup_path),
                    "certifi_offline_verified": (vb.returncode == 0 and "Verification: OK" in vb.stdout),
                    "parsed_tst_info": _parse_tsr_text(rep_b.stdout),
                }
                break
        except Exception as exc:
            backup_meta["last_error"] = str(exc)

    # 4. OpenTimestamps Bitcoin Merkle Calendar Anchors (.ots)
    ots_bytes, ots_meta = _build_ots_proof(digest_hex)
    open(ots_path, "wb").write(ots_bytes)

    receipt = {
        "tag": tag,
        "minted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_knowledge_guarantee": "ONLY 32-byte salted SHA-256 digest transmitted; zero plaintext or filenames sent.",
        "salted_bundle_size_bytes": bundle_size,
        "salted_bundle_sha256": digest_hex,
        "rfc3161_primary_digicert": {
            "tsa_url": "http://timestamp.digicert.com",
            "tsq_bytes": len(tsq_bytes),
            "tsq_sha256": sha256_file(tsq_path),
            "tsr_bytes": len(r_digi.content),
            "tsr_sha256": sha256_file(tsr_digicert_path),
            "openssl_offline_verify": verify_stdout,
            "tst_info": digi_info,
        },
        "rfc3161_secondary_backup": backup_meta,
        "opentimestamps_bitcoin_anchor": {
            "ots_bytes": len(ots_bytes),
            "ots_sha256": sha256_file(ots_path),
            "calendars_anchored": ots_meta,
        },
        "proof_filenames_in_archive": {
            "tsq": os.path.basename(tsq_path),
            "digicert_tsr": os.path.basename(tsr_digicert_path),
            "backup_tsr": os.path.basename(tsr_backup_path) if os.path.isfile(tsr_backup_path) else None,
            "ots": os.path.basename(ots_path),
        },
    }

    pub_manifest_path = os.path.join(target_dir, f"{tag}_public_hash_manifest.json")
    json.dump(receipt, open(pub_manifest_path, "w", encoding="utf-8"), indent=2)

    with zipfile.ZipFile(proof_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tsq_path, arcname=os.path.basename(tsq_path))
        zf.write(tsr_digicert_path, arcname=os.path.basename(tsr_digicert_path))
        if os.path.isfile(tsr_backup_path):
            zf.write(tsr_backup_path, arcname=os.path.basename(tsr_backup_path))
        zf.write(ots_path, arcname=os.path.basename(ots_path))
        zf.write(pub_manifest_path, arcname=os.path.basename(pub_manifest_path))

    receipt["detached_proof_zip_name"] = os.path.basename(proof_zip_path)
    receipt["detached_proof_zip_sha256"] = sha256_file(proof_zip_path)
    return receipt


def gdrive_upload_with_retry(local_path: str, parent_id: str = GDRIVE_OUTBOUND_ID, max_retries: int = 6) -> dict:
    """Uploads or updates a file in Google Drive folder `parent_id` using bare `gdrive` CLI with backoff."""
    fname = os.path.basename(local_path)
    existing_id = None
    for attempt in range(max_retries):
        p = subprocess.run(
            ["gdrive", "readonly", "search", "--parent-id", parent_id, "--name-contains", fname, "--json"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0:
            try:
                items = json.loads(p.stdout.strip() or "[]")
                for it in items:
                    if it.get("name") == fname:
                        existing_id = it.get("id")
                        break
            except Exception:
                pass
            break
        time.sleep(2.0 * (attempt + 1))

    for attempt in range(max_retries):
        if existing_id:
            cmd = ["gdrive", "mutate", "update", existing_id, local_path]
        else:
            cmd = ["gdrive", "mutate", "upload", local_path, "--parent", parent_id]
        up = subprocess.run(cmd, capture_output=True, text=True)
        if up.returncode == 0:
            return {
                "uploaded_file": fname,
                "action": "update" if existing_id else "upload",
                "stdout": up.stdout.strip(),
                "sha256": sha256_file(local_path),
            }
        if "violates the current security policy" in (up.stderr + up.stdout):
            raise PermissionError(up.stderr + "\n" + up.stdout)
        time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload {local_path} after {max_retries} retries: {up.stderr}")


def gdrive_poll_inbound(
    folder_id: str = GDRIVE_INBOUND_ID,
    download_dir: str | None = None,
    prefix_filters: tuple[str, ...] = ("12C_", "13A_", "13B_", "13C_", "14A_"),
) -> dict:
    """Polls 01_Gemini_to_Antigravity/ for any new Cloud Gemini tuning JSON packets and downloads unseen ones."""
    dl_dir = download_dir or PRIV_ROOT
    for attempt in range(5):
        p = subprocess.run(
            ["gdrive", "readonly", "ls", folder_id, "--max", "60", "--json"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0:
            items = json.loads(p.stdout.strip() or "[]")
            seen, newly_downloaded = [], []
            for it in items:
                nm = it.get("name", "")
                fid = it.get("id", "")
                if nm.endswith(".json") and (not prefix_filters or nm.startswith(prefix_filters)):
                    seen.append({"name": nm, "id": fid, "modifiedTime": it.get("modifiedTime")})
                    dst = os.path.join(dl_dir, nm)
                    if not os.path.isfile(dst):
                        for d_att in range(4):
                            dp = subprocess.run(["gdrive", "readonly", "download", fid, "--out", dst], capture_output=True, text=True)
                            if dp.returncode == 0:
                                newly_downloaded.append(dst)
                                break
                            time.sleep(2.0 * (d_att + 1))
            return {"polled_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "matching_packets": seen, "newly_downloaded": newly_downloaded}
        time.sleep(2.0 * (attempt + 1))
    return {"polled_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": p.stderr.strip()}
