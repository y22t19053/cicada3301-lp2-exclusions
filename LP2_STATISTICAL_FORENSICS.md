# *Liber Primus* Part 2 (`LP2`) Statistical Forensics & Structural Constraints

Quantitative structural diagnostics over the `12,956` unsolved runes of *Liber Primus* Part 2 (`LP2`, segments `0..54` corresponding to book pages `0..49` and `51..55`, `2,896` printed words, comma-joined SHA-256 `023312066df471005264b9cbe7997cb77d2a9a6a2dc9b3316d22674023af1585`).

Corresponding machine-readable summary: [`12C_LP2_STATISTICAL_FORENSICS.json`](lp2_phase2_three_waves/reports/12C_LP2_STATISTICAL_FORENSICS.json).

## 1. Modular Silent-Drop Alphabet Match (`V-SILENT`, `m = 35..36`) & Stream Continuity

If a doublet-avoidance or value-rejection filter operates via modular arithmetic `c = (p + k) mod m` where outputs `c >= 29` are silently omitted, the remaining `29` runic symbols (`0..28`) retain an effective doublet density governed by `m`:

* **Out-of-band digit alphabet rejected (`m = 45`)**: Including the decimal digits (`0..9`) yields `m = 45`, predicting `162.6` adjacent doublets across `12,956` runes (`Z = -6.05` against `86` observed, strongly rejected).
* **Exact prose punctuation & non-digit transcription match (`m = 35..36`)**: Both Cicada's solved `LP1 + LP2` prose punctuation inventory (`29` runes + space, `.`, `:`, `,`, `"`, `'`, `[?]`) and the non-digit master transcription alphabet (`29` runes + `-`, `.`, `/`, `&`, `$`, `%`, section mark) land directly on **`m = 35..36`**, predicting **`78.83` (`Z = +0.81`)** and **`89.34` (`Z = -0.355`)** doublets versus **`86` observed**.
* **Word-Break & Line-Break Stream Continuity**: Exactly **`23 / 86`** doublets straddle a printed word separator (`19.22` expected by chance, binomial `p = 0.36`) and **`4 / 86`** straddle line breaks (`3.94` expected). Thus any active `V-SILENT` (`m = 35..36`) or key-skip mechanism acted over the **continuous rune stream**, independent of printed `-` word boundaries; printed separators were therefore imposed on a separate layout layer or inherited via combined stream deletion.

## 2. `F`-Interrupter Census (`Z = +0.41` Null) & `T7` Cross-Divider Geometry

* **`F`-Interrupter Null on `LP2`**: `LP2` contains **`458` `F`-runes** (`3.535%`, compared to `1/29 = 3.448%` uniform expectation), of which **`260`** occur mid-word against **`255.5 +- 11.0`** null expectation (**`Z = +0.41`**). Unlike solved `LP1` pages (`p03`, `p14`), `LP2` exhibits zero statistical mid-word `F`-interrupter excess.
* **Extended Zero-Doublet Gap (`T7`, Indices `2739..4388`)**: `T7` spans **`1,649` runes** across segments `11..18` (book pages `11..18`), composed of three long consecutive zero-doublet gaps (`400`, `712`, and `537` runes). Endpoints at page `11` (offset `79`) and page `18` (offset `86`) show zero physical page-boundary alignment (Holm `p = 1.0`). Notably, the Section 2 to Section 3 transition on page `15` (red title at index `3603`, `$` divider at `3612`, `4x4` prime-Fibonacci `3299` grid) sits directly inside the central **`712`-rune zero-doublet gap (`3139..3851`)** without resetting the doublet-suppression regime.

## 3. Space-Locked 1-to-1 English Running-Key WFST Exclusion

Evaluating all `16` sign/Atbash/key-skip/strict/`F`-skip combinations with a space-locked dual-trie English running-key WFST yields:

* **Positive Control (`600`-rune synthetic `ATB_MINUS_KS + 2% F`-interrupter)**: `Z_LL = +16.48` (`+34.33` on uncorrupted stream), word-posterior entropy collapse **`Z_Hw = -6.87`**, and blind **`LCS = 0.784`**.
* **Real `LP2` Targets (`Seg 54` adjacent to *AN END*, `Seg 0`, and `T7` Core `2739..3600`)**: Maximum log-likelihood score across all `16` transforms remained **`Z_LL = +1.62` to `+2.77`** (`-4.91` to `-5.11` nats/rune, squarely inside the paired `0.664%`-doublet null band) with **zero word-posterior entropy collapse (`Z_Hw = +0.94` to `+3.26`)**. Space-locked 1-to-1 English running-key alignment is excluded on those slices.

## 4. `V-DELETE (p = 0.187)` Word-Length Blind Spot & Cross-Register Implications

* **14-Word Length-Run Blind Spot**: Under probabilistic character/rune deletion `V-DELETE (p = 0.187)` — the same parameter scale consistent with `LP2`'s `0.664%` residual doublet rate — 14-word exact length-run matching drops from `2,883` hits (`100%`) to **`0.00–0.10` hits** even on the exact unmodified true source book. Consequently, standard `106`-book running-key corpora are not excluded by exact word-length-run filters under `V-DELETE (p = 0.187)` or `V-SILENT (m = 35..36)`.
* **Space-Decoupled English & Non-English Distributional Survivors**: Order-preserving English under `V-DELETE (0.187)` leaves mean word length shorter (`3.30` letters-only, `4.04–4.10` rune+space vs `LP2` `4.474` runes/word) and mutual-information excess higher (`MI_z = +2.70..+7.39` vs `LP2` `+0.03`), whereas this matches upstream Round 50's observation that `LP2` printed word lengths align with English Latin-letter counts rather than un-deleted digraph-compressed rune lengths when spaces are decoupled. In-order `V-DELETE (0.187)` distributional survivors under printed word-length statistics (`mean ~ 4.474`) include word-compound Classical Mandarin Pinyin (`mean = 4.47`, `JS = 0.0096`, `MI_z = +1.88`), German (`mean = 4.42`, `JS = 0.0099`, `MI_z = +0.54`), and Latin prose (`mean = 4.58–4.72`, `%L2 = 14.7%` vs `LP2` `15.47%`, `MI_z = +0.42`), all subsequently swept in Phase 2 (`13A` Wave 2A & Wave 2B).

Author: Jason Yao (Independent Researcher, `@y22t19053`).
