# Preregistration Status & External Timestamp Vault (`PREREG_AND_TIMESTAMPS.md`)

## 1. Explicit `CROSS-LEDGER.md` Rule-2 Disclosure

Per `Dukotah/cicada3301/docs/CROSS-LEDGER.md`:

1. **Internal Pre-Execution Freezing (`2026-12-16`)**: All paired doublet-null thresholds, Bonferroni family bars, planted positive-control harnesses, and `c12_generator_hit.py` run-length criteria were frozen in code before each sweep executed on `2026-12-16`.
2. **External Cryptographic Timestamping (`2026-12-16`)**: Immediately after Stage 0 and Stage 1 completed, salted SHA-256 digests (`256-bit` CSPRNG salt, zero plaintext transmitted) of the private vaults were committed to two RFC 3161 Time Stamping Authorities (DigiCert and Sectigo) and three public Bitcoin OpenTimestamps calendars.
3. **Public Git Commit Date (`2026-12-21`)**: Because the first public GitHub commit of this repository is `2026-12-21` (after the `2026-12-16` runs), all interchange ledger rows submitted to `Dukotah/cicada3301` explicitly set `"threshold_fixed_in_advance": false` under the public-commit-before-output preregistration standard.

## 2. Anchored External Timestamp Manifests (`lp2_phase2_three_waves/timestamps/`)

Private salted archives (`*.tar.gz`) and private salt files (`LOCAL_ONLY_*`) are excluded from this public repository so held-out/sealed readings are never leaked; all public `.tsq`, `.tsr`, `.ots`, and public hash manifests are included for independent verification.

### 2.1 `13A_STAGE0_12B_ABDE_VAULT` (`2026-12-16T14:42:21Z`)
* **Salted bundle SHA-256 (`129,467` bytes)**: `aee75599f4f85d87d75da626bd100f1cf1239e7a2042554c6c527a95081b9f0c`
* **Salt commitment (`sha256(salt)`)**: `761ae20a2cd00cf7fd00b49b52480610b990214de9b47c69c923202fe2ca2da3`
* **DigiCert RFC 3161**: GMT `Dec 16 14:42:09 2026 GMT`, serial `0xD626E756B6167005D09733E7E64D2189`, `.tsr` SHA-256 `655c1ab0f5b9ad2f5e23c921582ddbc5f7d74da9068efb1d66a44720c52e0014`
* **Sectigo RFC 3161**: GMT `Dec 16 14:42:12 2026 GMT`, serial `0x24AF40F114B80F5D06C7E373BB0FE2545C527B2D`, `.tsr` SHA-256 `4224c8b42da6ee4d59bc98968a6120240cb12b111cd7000d8e4b03b649c83ae0`
* **OpenTimestamps (`.ots`, `845` bytes)**: SHA-256 `421dfa62c972344b639d2353e72d0d030e136386158084c07937f573addcb723` (anchored to `a.pool.opentimestamps.org`, `b.pool.opentimestamps.org`, and `alice.btc.calendar.opentimestamps.org`).

### 2.2 `13A_STAGE1_TIERC_GRAND_SLAM` (`2026-12-16T18:34:30Z`)
* **Salted bundle SHA-256 (`86,869` bytes)**: `7c644d4cf078ea0861395ad57e156b000fa3d81d7508f785ab8fbc05821dcd3f`
* **DigiCert RFC 3161**: GMT `Dec 16 18:34:23 2026 GMT`, serial `0x10AB1DF40095549AEECFB1726AE81D0B`, `.tsr` SHA-256 `9c1d17ac84c56c2d4d641ea1318324632e631ccf5750045a6ff8c420c1b67fc6`
* **Sectigo RFC 3161**: GMT `Dec 16 18:34:24 2026 GMT`, serial `0x7B70DEA10A7731B88B06CE7BD082178BAE394AF6`, `.tsr` SHA-256 `8ff85ef6332047c486a73782015052a69b751acb9d794a52e3590a450325c6af`
* **OpenTimestamps (`.ots`, `845` bytes)**: SHA-256 `27e22374774f1e3024739c96148ffbad6ae26c777b247aa1f305f688a7cec804`.

## 3. Offline & Calendar Verification Commands

```bash
# Inspect RFC 3161 TimeStampResp payloads offline
openssl ts -reply -in lp2_phase2_three_waves/timestamps/13A_STAGE0_12B_ABDE_VAULT_digicert.tsr -text
openssl ts -reply -in lp2_phase2_three_waves/timestamps/13A_STAGE1_TIERC_GRAND_SLAM_digicert.tsr -text

# Verify OpenTimestamps Bitcoin proofs (requires opentimestamps-client)
ots info lp2_phase2_three_waves/timestamps/13A_STAGE0_12B_ABDE_VAULT.ots
ots info lp2_phase2_three_waves/timestamps/13A_STAGE1_TIERC_GRAND_SLAM.ots
```
