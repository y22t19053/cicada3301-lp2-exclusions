# Cicada 3301 / Liber Primus (`LP2`) — Powered Negative Exclusion Campaigns & Tooling

Clean-room open-source release of our C++17 (32-core OpenMP/AVX2), OpenCL (RTX 4060 GPU), and CUDA/PyTorch tooling, standalone challenge solvers, and powered negative exclusion results across Challenge C12 (`#22`), Challenge C20 (`#46`), and the 12,956 unsolved runes of *Liber Primus* Part 2 (`LP2`, segments `0..54` = book pages `0..49` and `51..55` per `PAGE-NUMBERING.md`, comma-joined SHA-256 `023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585`).

> **Preregistration Disclosure (CROSS-LEDGER.md Rule 2)**: Internal paired-null gates and planted positive controls were frozen in code prior to sweep execution on `2026-12-16` and salted result bundles were anchored via RFC 3161 (DigiCert + Sectigo) and Bitcoin OpenTimestamps on `2026-12-16T14:42:09Z..18:34:24Z`. Because the first public Git commit is `2026-12-21`, every interchange ledger row explicitly reports `"threshold_fixed_in_advance": false` relative to public commit time. See [`PREREG_AND_TIMESTAMPS.md`](PREREG_AND_TIMESTAMPS.md).

## 1. Repository Layout

* [`c12_gpu_full_2pow32/`](c12_gpu_full_2pow32/): Cross-platform OpenCL host (`dlopen` on POSIX, `LoadLibraryA` on Windows) + split PRNG kernels (`c12_kernels_mt.cl`, `c12_kernels_lcg.cl`) covering 6 PRNG families (`19,595,788,287` seeds, `603,979,775,960` streams, `log2_search_B = 39.136`).
* [`c20_32core_waves/`](c20_32core_waves/): 32-core OpenMP/AVX2 C++17 engines for C20 Tiers 2 & 3 across Waves 1, 2, 2B, and 2C.
* [`lp2_phase1_multitradition/`](lp2_phase1_multitradition/): Phase 1 (`12A`) multi-tradition GPU running-key & multi-variant C23 sweep (`346` streams, `101,587,632` GP29 runes, `1,639` GPU scans = `166,502,128,848` alignments).
* [`lp2_phase2_three_waves/`](lp2_phase2_three_waves/): Phase 2 (`12B` + `13A`) weapons (`blade12b/` dual-engine WFST, 30-symbol `F`-epsilon WFST, V-DELETE solver, multi-view VRAM radar; `stage13a/` Tier-C subsequence WFST & LP2 Waves 2A/2B/2C; `reports/` full JSON receipts including `12C_LP2_STATISTICAL_FORENSICS.json`; `timestamps/` public `.ots`, `.tsq`, `.tsr`, and hash manifests).
* [`solvers/`](solvers/): Consolidated challenge solvers (`c3_fast_yao/` `7/7 QUALIFIED` C3 fast DP decoder & regime/beam-occupancy benchmark; `c21_blind_yao/` blind LP1 running-key solver; `c23_running_key_yao/` 5-tier C23 blind solver with `c23-models-v3` manifests, PG `#828` exclusion, and `c23_all_tiers_evaluation_summary.json`).
* [`LP2_STATISTICAL_FORENSICS.md`](LP2_STATISTICAL_FORENSICS.md), [`CITATION.cff`](CITATION.cff), and [`.github/workflows/ci.yml`](.github/workflows/ci.yml): LP2 `12C` statistical forensics diagnostics, citation metadata, and Ubuntu CI checks.

## 2. Campaign Summary & Explicit Boundaries

### 2.1 Challenge C12 (`#22`) — OpenCL Full-`2^32` PRNG Sweep (`c12_gpu_full_2pow32/`)
* **Hypothesis & Match Scope**: Tests whether any of 6 PRNG families across their actual seed ranges — `mt19937_std` (`2^32`), `php_mt` (`2^32`), `cpython3` (`2^32`), `lua_awk` (`2^32`), `tex_lehmer` (TeX Lehmer generator, `2^31-1`), and `tex_pdftex` (pdfTeX, `2^28`) — produces the LP2 mod-29 rune stream. Any match must start at the stream's first emitted rune, within 64 draws.
* 
* **Planted Positive Controls**: `8/8` (`100%`) pre-sweep and `8/8` (`100%`) post-sweep 16-rune planted runs recovered across all 6 kernels (`4.22..194+ Mseeds/s`).
* **Total Coverage**: `19,595,788,287` seeds, `603,979,775,960` streams (`log2_search_B = 39.136`, `c12_generator_hit.py` threshold `>= 14` runes), `290.57s` GPU wall time on RTX 4060 Laptop GPU (24 CUs).
* **Verdict**: **`0` hits `>= 14`** (`global_max_run = 10` at chance level).
* **Not Covered**: Full 48-bit state spaces (`2^48`) of `drand48` / Perl `srand` and `java.util.Random`, arbitrary multi-word shuffle pickers, and seeds `>= 2^32` in Python `random.seed(int)`.

| Wave | Kernel | Seeds Swept | Variants/Seed | Streams Tested | Elapsed | Max Run | Hits `>=14` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wave1a_mt19937_std` | `kernel_mt19937_std` | `4,294,967,296` | `30` | `128,849,018,880` | `22.12s` | `10` | `0` |
| `wave1b_php_mt` | `kernel_php_mt` | `4,294,967,296` | `40` | `171,798,691,840` | `19.59s` | `10` | `0` |
| `wave2b_tex_lehmer` | `kernel_tex_lehmer` | `2,147,483,647` | `40` | `85,899,345,880` | `11.90s` | `10` | `0` |
| `wave2c_tex_pdftex` | `kernel_tex_pdftex` | `268,435,456` | `10` | `2,684,354,560` | `2.35s` | `9` | `0` |
| `wave2a_cpython3` | `kernel_cpython3` | `4,294,967,296` | `10` | `42,949,672,960` | `124.15s` | `10` | `0` |
| `wave2d_lua_awk` | `kernel_lua_awk` | `4,294,967,296` | `40` | `171,798,691,840` | `106.36s` | `10` | `0` |

### 2.2 Challenge C20 (`#46`) — 32-Core C++17 OpenMP/AVX2 Mock-Book Negative Sweeps (`c20_32core_waves/`)

* **Wave 1 (`43,482,200` corpus runes, `planted_controls_passed = True`)**: V-DELETE 3 modes (`43.5M` offsets), `720` periodic V-DELETE climbs + `37.5M` V-PRODUCT offsets, exhaustive `29^5 = 41,022,296` Vig/Beaufort Gromark primers, `56 x 43.5M` affine running-key projections, and `53,760` plaintext autokey climbs. `0` SHA-256 hits.
* **Wave 2 (`53.029s`, `3/3` planted controls)**: `60,827,644` dict progressive/running-sum streams, `998,534` order-free streams, `8,776,078` two-keyword streams, `10,154,874` poly-Gromark/autokey streams, `37,298,213` forward / `80,780,413` reverse corpus runes, and `596,726,608` Wave-2 affine streams. `0` SHA-256 hits.
* **Wave 2B (`57.898s`, `3/3` planted controls)**: `19,239,952` Quagmire streams, `5,858,000` Ragbaby streams, and `900,000` multiplicative word-gematria streams. `0` SHA-256 hits.
* **Wave 2C (`4.10609s`, `2/2` planted controls, `7,150,506` corpus runes)**: `682,080` mod-29 Hill `2x2` matrices + Playfair-29 + Bifid-29 + Wave-2C corpus sweep. `0` SHA-256 hits.
* **Not Covered**: Tiers 2/3 keys outside the indexed corpora (`running_keys*_index.json`) and higher-order non-2x2 algebraic/nonlinear stream constructions.

### 2.3 LP2 Phase 1 & Phase 2 Negative Exclusions (`lp2_phase1_multitradition/`, `lp2_phase2_three_waves/`)

* **Phase 1 (`12A` Track 1A/1B/1C)**: `346` multi-tradition streams (`101,587,632` GP29 runes across East Asian, Sanskrit/Pali, Hermetic, Western esoteric, and classical texts) across 5 constructions (`KEYSKIP1`, `KEYSKIP2`, `V-BACK`, `V-DELETE`, `V-SILENT`). Positive power: `16/16` (`mean LCS 0.9493`); paired shuffled nulls: `0/8` FPs; LP2 sweep: `1,639` scans (`166,502,128,848` alignments), **`0` clearing segments**; Track 1C C23 multi-variant blind attack also **`0` clearing segments**.
  * **Stage-1 passing candidate rejected at Stage 2**: Page 45 (`KEYSKIP2`, key: Aquinas's *Summa*) crossed Stage 1 with `z1 = 8.38` (above the `8.05` threshold) and was rejected at Stage 2 (`pmax = 2.61`, English `-7.42`, East-Asian `z = 2.43`).
  * **Threshold criteria**: The actual sweep decision rule is Stage-1 `z_full >= 8.05` (`7.05` for short pages < 100 runes) plus any one of the panel, English, or East-Asian gates at `n = 4.77·10^9` (panel ~ `12.5`; `V-DELETE` and `V-SILENT` ~ `15.8`). The `Gumbel p=0.01` fitted values (`8.47..10.22`) were fitted only and never applied; `pmax >= 11.1217` is the power certificate threshold rather than the sweep threshold.
  * **Coverage scope**: The F-interrupter arcs and the other 22 extra modes ran on 12 pages only (`0, 1, 11–18, 29, 54`), not all 55 pages.
  * **Null scans (sanity check)**: 5–10 null scans per construction cannot calibrate a maximum over 1,639 scans; the decision rests on `bars_v3`, so the 30 null scans are described as a sanity check.
* **Phase 2 (`12B` Blade 2 & Blade 3)**: 30-symbol `F`-epsilon WFST (open-sourced from our C23 Tier E solver) & V-DELETE subsequence solver (`0/55` LP2 segments clearing paired null); Blade-3 `268,316,664`-rune 5-view VRAM radar (`RAW_FWD`, `RAW_REV`, `VERIFIED_LATIN_FWD_REV`, `PRIME_MOD29_ALL`, `CONSONANT_SKELETON_ALL`), `10/10` positive power, `0/8` paired null FPs, `76,745,081,875` anchor alignments, **`0` clearing segments**.
* **Phase 2 (`13A` Waves 2A / 2B / 2C)**:
  * **Wave 2A (`V-SILENT36` & `V-DELETE`, 106+ multi-register books + cross-`p15` `T7`)**: `396` GP29 streams (`120,313,535` runes) + `136` GP36 streams (`67,224,455` symbols); `8/12` rank-1 planted recovery; `24` paired doublet nulls (`bonferroni_z_gate = 9.427`); `93,520,677,600` VRAM trials across `63` targets (`max_observed_z_full = 7.79`, `max_z_over_24_paired_nulls = 4.341`), **`0` breakthroughs**.
  * **Wave 2B (Unspaced Cross-Language WFST)**: `48` evaluations across English, Latin, German, and Pinyin models; `24` paired nulls per slice (`max_z_ll_over_24_paired_nulls = 4.696`), **`0` breakthroughs**. Note: Latin `VSILENT36` calibration showed negative delta (`-0.0210` LL/rune) while `VDELETE` was `+0.0149` and English/German/Pinyin were positive (`+0.0159` to `+0.1028`).
  * **Wave 2C (Non-Running-Key Mechanisms)**: `232` evaluations across `58` slices covering 4 families (`F1` autokey rigid/doublet-filtered `m=29/35/36`, `F2` `p15` `3299` / `p50` `256`-token base-60 totient, `F3` columnar/boustrophedon/spiral shifts, `F4` `GL2(Z29)` & interrupted periodic Vigenere); `24` paired nulls per slice (`max_z_over_24_paired_nulls = 4.738`), **`0` breakthroughs**.
* **Not Covered**: Non-Gutenberg/private texts absent from the indexed manifests, 32+ key-skip rates beyond Wave 2B/Phase 1 bounds, and non-affine multi-layer steganographic or pixel-keyed schedules.

## 3. Build & Reproduction (Linux GCC / Windows MSVC C++17 & Python)

```bash
# Linux / macOS: C12 OpenCL host + CPU host-emit check (cases 1 & 4 host-matched; rest len=16; case 2 host-generated)
g++ -O3 -std=c++17 -Wall -Wextra -o c12_gpu_full_2pow32/c12_opencl_host c12_gpu_full_2pow32/c12_opencl_host.cpp -ldl
python3 c12_gpu_full_2pow32/verify_and_plant_c12.py --cpu-emit-only --tag selfcheck

# Linux: C20 / LP2 / C23 C++17 OpenMP solvers & manifest verification
g++ -O3 -std=c++17 -fopenmp -o /tmp/c20_solver_32core c20_32core_waves/c20_solver_32core.cpp
g++ -O3 -std=c++17 -fopenmp -o /tmp/lp2_multiconst_32core lp2_phase1_multitradition/lp2_multiconst_32core.cpp
g++ -O3 -std=c++17 -fopenmp -o /tmp/c23_wfst_fusion solvers/c23_running_key_yao/wfst_cpu/c23_wfst_fusion.cpp
python3 solvers/c23_running_key_yao/openmp_gpt2/rebuild_c23_models_v2.py --verify-manifests
```

```powershell
# Windows MSVC: C12 OpenCL host + GPU 8/8 planted-control sweep
cl /nologo /utf-8 /O2 /arch:AVX2 /std:c++17 /EHsc c12_gpu_full_2pow32\c12_opencl_host.cpp /Fe:c12_gpu_full_2pow32\c12_opencl_host.exe
python c12_gpu_full_2pow32\verify_and_plant_c12.py --tag selfcheck

# Windows MSVC: C20 & LP2 32-core engines
cl /nologo /utf-8 /O2 /openmp /arch:AVX2 /std:c++17 /EHsc c20_32core_waves\c20_solver_32core.cpp /Fe:c20_solver_32core.exe
cl /nologo /utf-8 /O2 /openmp /arch:AVX2 /std:c++17 /EHsc lp2_phase1_multitradition\lp2_multiconst_32core.cpp /Fe:lp2_multiconst_32core.exe
```

## 4. Release `v1.0.0` (`c23-models-v3` SHA-256 Verified Mirror)

GitHub Release `v1.0.0` hosts the complete zero-overlap `c23-models-v3` bundle (with Project Gutenberg `#828` physically excluded from `c23_wfst_latin_clean_v3.bin`) as a secondary failover mirror alongside `y22t19053/cicada3301` tag `c23-models-v3`:
* `c23_lexicon_homographs_v2.json.gz` (`846c5b940355b6a6ebf7bbe2cea4216c55eb1ef6f6328c449d415c79d0f9ea2f`)
* `c23_wfst_latin_clean_v3.bin.gz` (`fd792de5c3127e0d98e8ce26b6f75a2f0ad74e009749967149052be2f73272f5`)
* `c23_wfst_en_clean_v2.bin.gz` (`6feaa5b925ce2eb6454b986fc50180d3719d0f627309a3bba450297dfac8e548`)
* `c23_models_en_clean_v2.bin.gz` (`a52ebb72c1723f9e8114b1000fda8d2eec25fa3f69493789e6ea45c638944741`)
* `SHA256SUMS.txt` and `c23_models_v3_manifest.json`
