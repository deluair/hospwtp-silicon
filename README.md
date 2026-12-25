<p align="center">
  <img src="assets/header.jpg" alt="hospwtp-silicon — Capps-Dranove-Satterthwaite Hospital Merger WTP, Patient Diversion & Patient-Weighted ΔHHI in Raw ARM64 NEON" width="100%">
</p>

# `hospwtp-silicon`

**Capps–Dranove–Satterthwaite (2003) Semiparametric Hospital Merger Willingness-to-Pay ($\Delta\text{WTP}$), Exact Patient Diversion Ratios, Patient-Weighted $\Delta\text{HHI}$, Monopoly Share-Cap Sensitivity Sweep & 2023 Guidelines HHI-Threshold Descriptive Screen in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/hospwtp_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,634 bytes / 16.24 KiB**, **1,532 instructions**, **152 128-bit NEON `.2d` vector instructions**: `107` FP64 arithmetic/convert + `45` integer/shift/dup/permute) emitted directly from pure Python (`silicon/build_hospwtp.py`) with **zero C compiler, zero assembler, zero linker, and zero imported `libc`/`libm` symbols** (`nm -u` empty; the Mach-O header declares `/usr/lib/libSystem.B.dylib` via `LC_LOAD_DYLIB` per macOS `dyld` loader conventions with empty symbol tables, verified by full `otool -tvj` disassembly). All file I/O, descriptor-verified `fstat64` `(st_dev, st_ino)` anti-aliasing guards, `ftruncate`, anonymous virtual memory allocation, decimal stdout output, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/hospwtp_benchmark.png" alt="CMS HSAF 2025 Nationwide Hospital Merger Descriptive Screen across 4,245 hospitals and 48,413 overlapping pairs, Monopoly Share-Cap Sensitivity, and Balanced Interleaved Compute Latency on Apple M5 Max" width="100%">
</p>

---

## Primary-Source Federal Datasets & Pinned Provenance

Zero synthetic or mock data. Every empirical figure traces directly to two official CMS public-use releases verified read-only (exact 4-file inventory, mandatory provenance metadata, uncompressed archive SHA-256s, and byte-for-byte CSV re-derivation) via `scripts/fetch_data.py --verify` and `data/manifest.json`:

1. **CMS Hospital Service Area Public Use File (`CY 2025`, modified `2026-07-06`)**
   - Source: `https://data.cms.gov/sites/default/files/2026-06/5c0137be-b61d-4493-af6b-63a79b4a314c/Hospital_Service_Area_2025.csv`
   - Population coverage: per current CMS / data.gov HSAF metadata (`https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/hospital-service-area`, `https://catalog.data.gov/dataset/hospital-service-area`), the CY 2025 Hospital Service Area file aggregates **Medicare fee-for-service (FFS) and Medicare Advantage (MA)** inpatient hospital claims (not FFS-only).
   - Raw file: **1,175,708** ZIP $\times$ Medicare provider rows (`27,441,995` uncompressed bytes), of which **151,238** rows are unsuppressed (`TOTAL_CASES >= 11` per CMS small-cell privacy suppression).
   - Joined to General Acute Care & Critical Access Hospitals with 5-digit numeric ZIP codes (`data/cms_hsaf_2025_acute.csv`): **131,835** ZIP $\times$ hospital cells across **4,245** active hospitals, **28,959** 5-digit ZIP codes (**5,879** single-hospital "monopoly" ZIPs and **5,004** two-hospital ZIPs), **48,413** unique overlapping hospital pairs, **432,352** pairwise ZIP co-occurrences, and **13,594,346** Medicare inpatient discharges.
2. **CMS Hospital General Information (`xubh-q36u`, modified `2026-10-26`)**
   - Source: `https://data.cms.gov/provider-data/sites/default/files/resources/d3bf87c5505155f549d603688414f3c6_1793059553/Hospital_General_Information_2.csv`
   - Raw catalog: **5,435** Medicare-certified facilities, restricted to general acute-care inpatient facilities (`Acute Care Hospitals` + `Critical Access Hospitals`), yielding **4,245** matched hospitals in `data/cms_hospitals_2026.csv` (facility name, city, state, county, type, ownership, CMS star rating).

### Pinned SHA-256 Receipts (`data/manifest.json`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `data/raw/Hospital_Service_Area_2025.csv.gz` | `5,109,944` | `53d63cbb0ccd806fd28981275b1353229bf51d5569cdb9712bbeaedfc5d32f77` |
| `data/raw/Hospital_General_Information_2.csv.gz` | `256,103` | `73396d4e696ef5384082a077e9727d5e447ccbcf9a778165ffd844f8a2896c68` |
| `data/cms_hospitals_2026.csv` (LF) | `527,955` | `c07cdbf33dda35e6a00311cd29cab7001e12f217308bc394cdd7a283e1ad479d` |
| `data/cms_hsaf_2025_acute.csv` (LF) | `5,470,252` | `c50ff1c30df74bfa065f69a228cc56a341da8565d0be9d525842b8671f00e0c1` |

### Methodological References
1. Capps, C., Dranove, D., & Satterthwaite, M. (2003). *Competition and Market Power in Option Demand Markets*. RAND Journal of Economics, 34(4), 737–763.
2. Gaynor, M., & Town, R. J. (2012). *Competition in Health Care Markets*. Handbook of Health Economics, Vol. 2, 499–637.
3. Gowrisankaran, G., Nevo, A., & Town, R. (2015). *Mergers When Prices Are Negotiated: Evidence from the Hospital Industry*. American Economic Review, 105(1), 172–203.
4. Kessler, D. P., & McClellan, M. B. (2000). *Is Hospital Competition Socially Wasteful?* Quarterly Journal of Economics, 115(2), 577–615.
5. U.S. Department of Justice & Federal Trade Commission (2023). *Merger Guidelines*, Guideline 1 (structural presumption thresholds in a properly defined relevant market: post-merger $\text{HHI} > 1{,}800$ with $\Delta\text{HHI} > 100$, **or** combined market share $> 30\%$ with $\Delta\text{HHI} > 100$).

---

## Econometric Formulation & Apple Silicon NEON Architecture

Let $q_{zj} > 0$ be Medicare (FFS + MA) inpatient discharges from 5-digit ZIP $z \in \{0, \dots, Z-1\}$ to hospital $j \in \{0, \dots, H-1\}$, $N_z = \sum_k q_{zk}$, $s_{zj} = q_{zj} / N_z$, and $Q_j = \sum_z q_{zj}$. All four stages execute inside `dist/hospwtp_arm64` (`16.24 KiB`):

1. **Pass 1A — ZIP Shares, ZIP-Level Concentration & Hospital-Level Patient-Weighted HHI:**
   $$\text{HHI}_z = 10{,}000 \sum_{k \in z} s_{zk}^2, \qquad \text{HHI}_j = \frac{\sum_z q_{zj}\,\text{HHI}_z}{Q_j}$$
   Vectorized 2-wide in 128-bit NEON `.2d` (`fadd.2d`, `fmul.2d`, `fmla.2d`, `faddp`).
2. **Pass 1B — Standalone Capps–Dranove–Satterthwaite WTP with Branchless Monopoly Cap Sweep:**
   $$\text{WTP}_j(s_{\text{cap}}) = \sum_z N_z \Big[-\ln\!\big(1 - \min(s_{zj}, s_{\text{cap}})\big)\Big], \qquad s_{\text{cap}} \in \{0.95,\; 0.99,\; 0.999\}$$
   Evaluated across all `131,835` rows using IEEE-754 NaN-propagating `fmin.2d` + inline zero-memory-load hoisted `ln_2d` (all 15 vector constants—mantissa-centering magic `0x3FE6A09E667F3BCD`, mask, `1.0`, Cody–Waite `LN2_HI`/`LN2_LO`, degree-19 odd Taylor coefficients `1/19 .. 1/3`, and subnormal scaling factor $2^{54}$—permanently resident in `v16..v30`). Branchless $2^{54}$ normalization (`sshr.2d #52`, `cmeq.2d #0`, `fmul.2d`, `bit.16b`) ensures full IEEE-754 accuracy down to the smallest positive subnormal ($2^{-1074} \approx 4.94 \times 10^{-324}$).
3. **Pass 2A — Sparse All-Overlapping-Pairs Co-Occurrence NEON Sweep (`48,413` Pairs, `432,352` Interactions):**
   For every overlapping hospital pair $(a, b)$ ($a < b$) sharing ZIP set $\mathcal{Z}_{ab}$, non-shared ZIP terms cancel identically in $\Delta\text{WTP}_{ab} = \text{WTP}_{a \cup b} - \text{WTP}_a - \text{WTP}_b$. Combining the three logarithms into a single well-conditioned ratio evaluates **two pairs per single inline `ln_2d` evaluation**:
   $$\Delta\text{WTP}_{ab}(s_{\text{cap}}) = \sum_{z \in \mathcal{Z}_{ab}} -N_z \ln\!\left(\frac{1 - \min(s_{za} + s_{zb}, s_{\text{cap}})}{\big(1 - \min(s_{za}, s_{\text{cap}})\big)\big(1 - \min(s_{zb}, s_{\text{cap}})\big)}\right)$$
   Simultaneously accumulates exact bidirectional logit diversion ratios and patient-weighted $\Delta\text{HHI}_{ab}$ in 2-wide NEON `.2d` (`zip1.2d`/`zip2.2d` contiguous pair updates + inlined open-addressing 3-instruction Fibonacci hash `eor` / `mul` / `lsrv` into cache-aligned 16-byte `{key, idx, pad}` slots with zero inner-loop stack spills):
   $$D_{a \to b} = \frac{1}{Q_a} \sum_{z \in \mathcal{Z}_{ab}} N_z \frac{s_{za} s_{zb}}{1 - s_{za}}, \qquad \Delta\text{HHI}_{ab} = \frac{\sum_{z \in \mathcal{Z}_{ab}} (q_{za} + q_{zb}) \cdot 20{,}000\, s_{za} s_{zb}}{Q_a + Q_b}$$
4. **Pass 2B — Combined Post-Merger Patient-Weighted HHI, `%ΔWTP` & Guidelines-Threshold Descriptive Screen:**
   $$\text{HHI}_{ab}^{\text{pre}} = \frac{\sum_z (q_{za} + q_{zb})\text{HHI}_z}{Q_a + Q_b}, \qquad \text{HHI}_{ab}^{\text{post}} = \text{HHI}_{ab}^{\text{pre}} + \Delta\text{HHI}_{ab}, \qquad \%\Delta\text{WTP}_{ab}(s_{\text{cap}}) = 100 \cdot \frac{\Delta\text{WTP}_{ab}(s_{\text{cap}})}{\text{WTP}_a(s_{\text{cap}}) + \text{WTP}_b(s_{\text{cap}})}$$
   Applies the **2023 Merger Guidelines HHI thresholds** as a **descriptive screen** on patient-weighted ZIP HHIs ($\text{HHI}^{\text{post}} > 1{,}800$ and $\Delta\text{HHI} > 100$) alongside $\%\Delta\text{WTP}(0.99) \ge 5\%$. Because patient-weighted ZIP HHI is a descriptive proxy rather than an HHI inside a formally defined relevant antitrust market (and because the 2023 Guidelines' second structural prong—combined share $> 30\%$ with $\Delta\text{HHI} > 100$—is not evaluated without a defined relevant market), threshold crossings flag pairs for further review rather than establishing a legal structural presumption.

---

## Empirical Findings — Nationwide CMS HSAF 2025 Descriptive Screen

Across all **4,245** General Acute Care & Critical Access hospitals (`13,594,346` discharges), median hospital patient-weighted HHI is **`3,410`** (unweighted mean **`3,619`**, discharge-weighted mean **`3,854`**). Every empirical number below is read directly from `data/benchmark_results.json`:

### 1. Guidelines-Threshold Descriptive Screen Quadrants & Monopoly Share-Cap Sensitivity (`48,413` Overlapping Pairs)

At the reference cap $s_{\text{cap}} = 0.99$:
- **2023 Guidelines HHI-Threshold Descriptive Screen (`post-HHI > 1,800` & `ΔHHI > 100` on patient-weighted ZIP HHIs):** **`7,271`** pairs (`15.0%`)
- **Capps–Dranove–Satterthwaite `%ΔWTP >= 5%`:** **`3,021`** pairs (`6.2%`), of which **`3,014`** (`99.8%`) also cross the HHI-threshold screen (`7` pairs cross `%ΔWTP >= 5%` alone, while **`4,257`** pairs cross the HHI screen with `%ΔWTP < 5%`)
- **Below both thresholds:** **`41,135`** pairs (`85.0%`)

| Monopoly Cap $s_{\text{cap}}$ | Total Standalone WTP | Median Hospital WTP | Pairs $\%\Delta\text{WTP} \ge 5\%$ | Pairs $\%\Delta\text{WTP} \ge 10\%$ | Both HHI Screen & $\%\Delta\text{WTP} \ge 5\%$ | Capped Multi-Hosp ZIPs | Neg. ZIP-Pair Contribs / Pairs / Net-Neg Pairs | Median / P90 / P99 $\%\Delta\text{WTP}$ | Max $\Delta\text{WTP}$ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`0.95`** | `18,634,469` | `1,442.1` | `2,884` | `1,209` | `2,881` | `81` | `152` / `90` / `15`\* | `0.1160%` / `2.97%` / `17.92%` | `79,184` |
| **`0.99`** (ref) | `18,959,381` | `1,458.0` | `3,021` | `1,306` | `3,014` | `0` | `0` / `0` / `0` | `0.1149%` / `3.07%` / `19.02%` | `100,226` |
| **`0.999`** | `19,378,972` | `1,480.7` | `3,131` | `1,399` | `3,113` | `0` | `0` / `0` / `0` | `0.1132%` / `3.14%` / `20.23%` | `115,808` |

\* *Cap-sensitivity behavior & `s_cap = 0.95` boundary artifact:*
- Raising $s_{\text{cap}}$ from `0.99` to `0.999` **decreases** `%\Delta WTP` for **`33,654` of `48,413` pairs (`69.5%`)** (while increasing it for `2,074` pairs that share two-hospital or high-combined-share ZIPs hitting the cap), causing the **median `%\Delta WTP` to fall** (`0.1160% → 0.1149% → 0.1132%`) even as upper-tail P90/P99 and top duopoly magnitudes rise. Mechanically, raising $s_{\text{cap}}$ inflates standalone denominator $\text{WTP}_a + \text{WTP}_b$ whenever either hospital has single-hospital ("monopoly") ZIPs (`5,879` ZIPs), shrinking $\%\Delta\text{WTP}$ for pairs whose overlap ZIPs do not hit the cap.
- At `s_cap = 0.95`, `81` multi-hospital ZIPs have an individual share $\ge 0.95$, and `152` ZIP-pair contributions across `90` pairs turn negative (yielding `15` net-negative pairs). Negative contributions occur both when one hospital hits `s_cap` and even when neither individual share reaches `s_cap` whenever $s_a + s_b > s_{\text{cap}}$ and $(1 - s_{\text{cap}}) > (1 - s_a)(1 - s_b)$. At `s_cap = 0.99` and `0.999`, **zero** multi-hospital ZIPs hit $s_j \ge s_{\text{cap}}$ and **zero** ZIP-pair contributions are negative.
- Across all `48,413` pairs, rank correlation between `0.99` and `0.999` is Spearman $\rho = 0.9999$ for $\Delta\text{WTP}$ and $\rho = 0.9998$ for $\%\Delta\text{WTP}$ (`0.95` vs `0.99`: $\rho = 0.9981$ for both); top-20 absolute $\Delta\text{WTP}$ overlap is `15/20` (`0.95` vs `0.99`) and `16/20` (`0.99` vs `0.999`).

### 2. Top 10 Hypothetical U.S. Hospital Merger Pairs by Absolute $\Delta\text{WTP}$ (`s_cap = 0.99`)

| Rank | Hypothetical Hospital Pair (City, State) | Shared ZIPs | $\Delta\text{WTP}_{0.99}$ | $\%\Delta\text{WTP}$ (`0.95` / `0.99` / `0.999`) | Diversion $D_{a\to b}$ / $D_{b\to a}$ | Pre $\to$ Post HHI ($\Delta\text{HHI}$) |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: |
| 1 | **Orlando Health** + **AdventHealth Orlando** (Orlando, FL) | `180` | `100,226` | `48.9%` / `61.7%` / `64.5%` | `0.627` / `0.530` | `5,043 → 7,075` (`+2,032`) |
| 2 | **St. Luke's Hospital** + **Lehigh Valley Hospital** (Bethlehem/Allentown, PA) | `109` | `86,903` | `72.1%` / `118.6%` / `156.9%` | `0.743` / `0.669` | `4,816 → 7,818` (`+3,002`) |
| 3 | **Novant Health Forsyth** + **North Carolina Baptist** (Winston-Salem, NC) | `120` | `61,963` | `67.6%` / `113.4%` / `143.2%` | `0.715` / `0.528` | `4,758 → 7,478` (`+2,720`) |
| 4 | **UF Health Shands** + **HCA Florida North Florida** (Gainesville, FL) | `85` | `55,606` | `72.9%` / `127.0%` / `178.8%` | `0.589` / `0.715` | `4,525 → 7,487` (`+2,962`) |
| 5 | **Naples Community** + **Physicians Regional – Pine Ridge** (Naples, FL) | `36` | `46,478` | `90.0%` / `121.2%` / `121.5%` | `0.748` / `0.884` | `5,014 → 8,559` (`+3,546`) |
| 6 | **Cox Medical Centers** + **Mercy Hospital Springfield** (Springfield, MO) | `106` | `44,795` | `87.0%` / `119.0%` / `138.7%` | `0.757` / `0.676` | `4,356 → 7,732` (`+3,377`) |
| 7 | **Deaconess Hospital** + **Ascension St. Vincent** (Evansville, IN) | `69` | `44,337` | `58.4%` / `109.6%` / `146.8%` | `0.623` / `0.818` | `5,406 → 7,940` (`+2,534`) |
| 8 | **UCH-Memorial** + **Centura Penrose–St. Francis** (Colorado Springs, CO) | `60` | `41,471` | `97.1%` / `133.0%` / `153.3%` | `0.817` / `0.777` | `4,815 → 8,596` (`+3,781`) |
| 9 | **Carilion Medical Center** + **LewisGale Medical Center** (Roanoke/Salem, VA) | `85` | `39,954` | `69.7%` / `112.1%` / `124.5%` | `0.577` / `0.740` | `4,692 → 7,397` (`+2,704`) |
| 10 | **Tallahassee Memorial** + **HCA Florida Capital** (Tallahassee, FL) | `47` | `37,962` | `94.3%` / `129.5%` / `140.1%` | `0.778` / `0.894` | `5,032 → 8,667` (`+3,635`) |

### 3. Top 5 Large-Hospital Hypothetical Merger Pairs ($Q_a, Q_b \ge 2{,}000$ Discharges) by Proportional Bargaining Leverage (`%ΔWTP`, `s_cap = 0.99`)

Pairs in this table are filtered strictly by Medicare discharge volume ($Q_a, Q_b \ge 2{,}000$ discharges per hospital) and ranked by $\%\Delta\text{WTP}_{0.99}$ (not filtered on market structure):

| Rank | Hypothetical Hospital Pair (City, State) | Shared ZIPs | $\%\Delta\text{WTP}_{0.99}$ | $\Delta\text{WTP}_{0.99}$ | Diversion $D_{a\to b}$ / $D_{b\to a}$ | Pre $\to$ Post HHI ($\Delta\text{HHI}$) |
| :---: | :--- | ---: | ---: | ---: | :---: | :---: |
| 1 | **Billings Clinic** + **Intermountain St. Vincent** (Billings, MT) | `57` | **`149.63%`** | `25,576` | `0.693` / `0.818` | `4,991 → 8,489` (`+3,498`) |
| 2 | **Covenant Medical Center** + **University Medical Center** (Lubbock, TX) | `80` | **`136.58%`** | `36,479` | `0.704` / `0.815` | `4,762 → 8,174` (`+3,412`) |
| 3 | **Ascension Sacred Heart Bay** + **HCA Florida Gulf Coast** (Panama City, FL) | `32` | **`135.99%`** | `22,580` | `0.786` / `0.822` | `4,533 → 8,329` (`+3,796`) |
| 4 | **UCH-Memorial** + **Centura Penrose–St. Francis** (Colorado Springs, CO) | `60` | **`132.95%`** | `41,471` | `0.817` / `0.777` | `4,815 → 8,596` (`+3,781`) |
| 5 | **Tallahassee Memorial** + **HCA Florida Capital** (Tallahassee, FL) | `47` | **`129.48%`** | `37,962` | `0.778` / `0.894` | `5,032 → 8,667` (`+3,635`) |

---

## Rotated Interleaved Benchmarks, Direct `ln_2d` ULP & Class-A Parity

Strictly **equal-rep balanced $S_3$ interleaved** timing (`reps = 12` rounds = two full cycles of all 6 permutations of the three native engines followed by Python, after 1 warmup round, eliminating post-Python L2/SLC cache carry-over bias). For the three native binaries (`ARM64`, `NEON-C`, `Scalar-C`), `open`/`mmap`, validation, `MAP_ANON` workspace allocation, and post-compute finiteness checks execute **outside** the `isb; mrs CNTVCT_EL0` timer (with live `CNTFRQ_EL0` recorded per binary). The Python/NumPy reference oracle allocates intermediate NumPy arrays **inside** its `perf_counter_ns` timer. Hardware: **Apple M5 Max** (`macOS 27.3.1`, `arm64`, `Apple clang 21.0.0`, Python `3.13.18`).

| Engine | Binary Size | Live `CNTFRQ_EL0` | Median Latency (`reps=12`) | Min Latency | Cap-Coocc / Sec | Speedup (ARM64 vs Engine) | Floored Rel Parity vs Python (`hosp` / `pair`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Raw ARM64 NEON (`dist/hospwtp_arm64`)** | **`16,634 B`** (`0 libc`) | `24,000,000 Hz`\* | **`5.68 ms`** | `5.53 ms` | `228.2 M/s` | `1.00×` | Class A (`2.43e-15` / `5.01e-13`) |
| **NEON-C Intrinsics (`clang -O3 -mcpu=native`)** | `34,640 B` | `1,000,000,000 Hz`\* | **`5.59 ms`** | `5.37 ms` | `231.8 M/s` | **`0.98×`** | Class A (`2.43e-15` / `5.01e-13`) |
| **Scalar C (`-O3 -fno-tree-vectorize -mcpu=native`, `libm log`)**† | `34,632 B` | `1,000,000,000 Hz`\* | `8.40 ms` | `8.15 ms` | `154.4 M/s` | **`1.48×`**† | Class A (`2.43e-15` / `5.01e-13`) |
| **Python NumPy Reference Oracle**‡ | — | `perf_counter_ns` | `174.43 ms` | `172.27 ms` | `7.4 M/s` | **`30.69×`**‡ | Reference |

\* *Live `CNTFRQ_EL0` virtualization note:* On Apple M5 Max (`macOS 27.3.1`), XNU exposes `CNTFRQ_EL0 = 1,000,000,000 Hz` (`1 GHz`) to binaries linked with newer `LC_BUILD_VERSION` SDK targets (`clang`) and virtualizes `CNTFRQ_EL0 = 24,000,000 Hz` (`24 MHz`) for macOS 14.0 `LC_BUILD_VERSION` targets (`dist/hospwtp_arm64`). Recording live `CNTFRQ_EL0` inside every binary header eliminates hardcoded-frequency drift completely.  
† *Scalar-C `libm log` note:* `build/hospwtp_c` evaluates Apple `libm` `log()`, whereas `dist/hospwtp_arm64` and `build/hospwtp_c_simd` evaluate the identical branch-free degree-19 `ln_2d` routine. The `1.48×` gain vs Scalar-C therefore reflects both 2-wide NEON vectorization and polynomial-vs-`libm` evaluation.  
‡ *Python timing scope note:* Unlike the three native binaries, `run_python_oracle` allocates intermediate NumPy arrays inside its timed block.

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **`arm64_ms`** | `5.6834 ms` (`5.68 ms` median across `reps=12` balanced $S_3$ interleaved rounds; min `5.5263 ms`) |
| **`fair_c_ms`** | `5.5944 ms` (`5.59 ms` median, `clang -O3 -mcpu=native`, strict IEEE-754; min `5.3732 ms`) |
| **`live_ratio`** | **`0.984×`** (`fair_c_ms / arm64_ms = 5.5944 / 5.6834`) |
| **`prior_ratio`** | `1.001×` (Apple M5 prior receipt `6.632 / 6.627 ms`; pre-fix live M5 Max baseline `1.013×`, `6.103 / 6.026 ms`) |
| **`handicap_fixed`** | Symmetric: ARM64 replaced 5× `eor.16b` stalls with `movi.2d #0`, converted hot 2-branch loops to 1-branch bottom-tested (`subs`/`cmp`), branchless `cinc`/`cset` flags, inlined Pass 2A tail `ln_2d`, early `fdiv.2d` schedule, `ld1r.2d`/`ldp_w_post`, 2-wide Pass 2B `fdiv.2d` (`6.03 -> 5.68 ms`); C-SIMD added C99 `restrict` via `run_screen_neon` + disjoint `po0`/`po1`/`ha`/`hb`, `__attribute__((always_inline))` on `neon_ln_2d` & `ht_find_or_insert`, matched `vzip1q`/`vzip2q` updates (`6.10 -> 5.59 ms`); harness upgraded to balanced $S_3$ permutations (`reps=12`) |
| **`c_ffast_math_check`** | **PASS — ZERO `-ffast-math`** (no `-Ofast`, `-fno-math-errno`, or `-finite-math-only`; strict IEEE-754 `clang -O3 -mcpu=native -Wall -Wextra -Werror`) |
| **`verdict`** | **STATISTICAL TIE (`0.984×`)** — Class-A strict IEEE-754 FP64 parity (`hosp_out` 0 ULP, `pair_out` `<= 4 ULP` vs NEON-C; direct `ln_2d` `<= 2.0 ULP` vs 50-digit Decimal); `scripts/verify.sh` 6/6 gates PASS |

- **ARM64 vs NEON-C parity (verified in `data/benchmark_results.json`):**
  - `hosp_out`: **`0` of `21,225`** values differ (`0 ULP`, bit-for-bit identical).
  - `pair_out`: **`10,736` of `580,956`** values differ, max IEEE-754 distance **`4 ULP`**, max floored relative diff **`5.83e-16`** (and max unfloored non-zero relative diff **`5.83e-16`**; ~`2.6` machine epsilons, arising from fused-vs-unfused intermediate instruction scheduling).
  - All native engines (`arm64`, `neon_c`, `scalar_c`) match Python to Class-A parity (`hosp_out` floored & unfloored non-zero max rel **`2.43e-15`**; `pair_out` floored max rel **`5.01e-13`**, unfloored non-zero max rel **`4.13e-12`**).
- **Direct binary `ln_2d` ULP audit (`mode = 1` vs 50-digit `Decimal` across `3,218` points including `505` IEEE-754 subnormals down to $2^{-1074} \approx 4.94 \times 10^{-324}$, `1e-310`, dense `1 - s ∈ [1e-4, 1)`, near-1 points including `1.014865304`, and `DBL_MAX`):**
  - `dist/hospwtp_arm64` & `build/hospwtp_c_simd`: **`max = 2.00 ULP`** (tested `<= 3.0 ULP`), **`p99 = 1.00 ULP`**, **`median = 0.00 ULP`**, `max_rel_err = 2.85e-16`, `ln(1.0) == 0.0` exact, `ln(5e-324) == -744.4400719213812` (`0.00 ULP`).

---

## Hardened Binary Contract & Local Verification

`dist/hospwtp_arm64`, `build/hospwtp_c_simd`, and `build/hospwtp_c` enforce identical deterministic exit codes. Exit codes `0, 1, 2, 3, 4, 5, 7` (including exact-path, symlink, and hardlink aliasing, output-open failure, `EFBIG` write failure, subnormal `ln_2d`, and finite-input overflow) are tested end-to-end across all three binaries in `tests/test_parity.py`; exit code `6` guards `SYS_mmap MAP_ANON` OOM allocation failure:

| Exit Code | Condition |
| :---: | :--- |
| `0` | Success (`HOSPWTPO` binary output written after descriptor-verified `fstat64` anti-aliasing check and `ftruncate(out_fd, 0)`) |
| `1` | Invalid CLI arguments (`argc != 3`) |
| `2` | Input file missing, unreadable, `fstat64`/`lseek`/`mmap` error, or `< 64 B` |
| `3` | Corrupt `HOSPWTPI` header (magic, version, mode, bounds, non-zero reserved, `E > 50M` overflow guard, or byte-length mismatch) |
| `4` | Input == output aliasing (exact path string OR matching `(st_dev, st_ino)` via symlink/hardlink verified on the opened `out_fd` with `in_fd` still open before any `ftruncate`, failing closed on `fstat64` error), or output open failure |
| `5` | Output `ftruncate`, `write`, or `close` error |
| `6` | Anonymous `SYS_mmap` workspace allocation failure |
| `7` | Input domain violation (`NaN`/`±Inf`, `s_cap ∉ (0, 1)`, negative thresholds, non-monotonic `zip_off`, out-of-range/duplicate/unsorted `row_hosp`, `cases <= 0`) **or** post-compute output IEEE-754 finiteness violation (e.g., `1/(1 - s_a)` division-by-zero when `s_a` rounds to `1.0`, or finite-input arithmetic overflow in `N_z`/HHI/WTP) — fails before writing output |

### Reproduce & Verify Locally (`$0` CI Spend)

```bash
uv sync --dev
bash scripts/verify.sh
```

`scripts/verify.sh` runs all 6 mandatory local gates: (1) read-only `data/manifest.json` exact 4-file, provenance, uncompressed archive, and byte-for-byte CSV re-derivation verification, (2) raw Mach-O build + `<= 65,536 B` + unmasked `nm -u` empty + `codesign -vvv` + NEON `.2d` disassembly check, (3) `-Wall -Wextra -Werror` compilation of matched Scalar-C and NEON-C baselines, (4) full `pytest` hygiene, safety exit-code, aliasing, subnormal `ln_2d` ULP, overflow, duopoly, and Class-A parity suite, (5) `benchmark_results.json` (tied directly to live built binary SHA-256 hashes) + chart + mandatory `ruff` lint + LF check, and (6) zero `.github/workflows` check (`BILLABLE: none`).

---

## Scope, Limitations & Engineering Tradeoffs

1. **Medicare Inpatient Claims Only (FFS + Medicare Advantage; Not Commercial Insurance):** Per current CY 2025 CMS HSAF metadata, these discharge counts include **Medicare fee-for-service (FFS) and Medicare Advantage (MA)** inpatient hospital claims. Commercial-insurer hospital choice—where negotiated hospital-insurer prices are actually set—differs systematically across obstetrics, pediatrics, behavioral health, and working-age employer networks, and outpatient/ambulatory surgery substitution is excluded.
2. **CMS Small-Cell Suppression (`< 11` Discharges) — Ambiguous Net Bias on $\Delta\text{WTP}$:** CMS masks every ZIP $\times$ provider cell with fewer than `11` discharges (`1,024,470` of `1,175,708` raw rows). Omitting small-flow competitors inflates observed ZIP shares $s_{zj}$ and single-hospital ZIP counts (`5,879`), which pushes $\text{HHI}$ and per-ZIP $-\ln(1 - s)$ upward, **but** simultaneously shrinks observed ZIP totals $N_z$ and drops pair overlaps from $\mathcal{Z}_{ab}$, which pushes $\Delta\text{WTP}$ downward. The net bias on $\Delta\text{WTP}$ is therefore **ambiguous in sign**.
3. **5-Digit ZIP Proxy & Absence of Clinical Case-Mix, Travel Time, or Prices:** Filtering to 5-digit numeric codes (`len == 5`, digits only) does not guarantee valid USPS residential ZIP codes (PO boxes, institutional/special-purpose codes, or unassigned codes may remain). Semiparametric ZIP-level WTP assumes homogeneous choice probabilities within each 5-digit ZIP; litigation-grade Capps–Dranove–Satterthwaite models condition on patient-level DRG/MDC clinical severity, age, and travel time and link $\Delta\text{WTP}$ to negotiated commercial prices.
4. **Facility-Level CCNs, Common Ownership & Multi-Campus Reporting:** CMS HSAF reports discharges by CMS Certification Number (`CCN`), not corporate health-system parent. Some overlapping pairs may already share common system ownership or joint operating agreements, while a single CCN can also span multiple physical hospital campuses. Enforcement analysis must map CCNs to system ownership and campus footprints before computing incremental merger effects.
5. **Descriptive Screen vs. DOJ/FTC Structural Presumption:** The `7,271` pairs crossing `post-HHI > 1,800` and `ΔHHI > 100` reflect patient-weighted averages of 5-digit ZIP HHIs, **not** firm-level HHI inside a formally defined relevant geographic antitrust market, and do not evaluate the 2023 Merger Guidelines' second structural prong (combined market share `> 30%` with `ΔHHI > 100`). $\Delta\text{WTP}$, diversion ratios, and patient-weighted $\Delta\text{HHI}$ are first-stage descriptive screens, not structural price-effect predictions or legal presumptions.
6. **Monopoly Share-Cap (`s -> 1`) Regularization Sensitivity:** Because $-\ln(1 - s) \to +\infty$ as $s \to 1$, both single-hospital ZIPs (`5,879`) and two-hospital ZIPs (`5,004` where $s_a + s_b = 1$) require a cap $s_{\text{cap}} < 1$. As documented above, raising $s_{\text{cap}}$ from `0.99` to `0.999` increases top-tail duopoly $\Delta\text{WTP}$ and $\%\Delta\text{WTP}$ while **decreasing** $\%\Delta\text{WTP}$ for `33,654` of `48,413` pairs (`69.5%`) and lowering median $\%\Delta\text{WTP}$ (`0.1149% → 0.1132%`), and an aggressive cap (`0.95`) induces `152` negative ZIP-pair contributions across `90` pairs (`15` net-negative pairs).
7. **Engineering Tradeoffs:**
   - **Performance vs. `clang -O3` NEON-C (`5.68 ms` vs `5.59 ms`, `0.98×`):** After symmetric handicap fixes on both sides (ARM64: `movi.2d #0`, 1-branch bottom-tested loops, branchless flags, early `fdiv.2d` schedule, `ld1r.2d`; C-SIMD: C99 `restrict` + `__attribute__((always_inline))` + matched `vzip1q`/`vzip2q`), `dist/hospwtp_arm64` is in a statistical tie with `Apple clang 21.0.0 -O3 -mcpu=native` NEON-C (`228.2 M/s` vs `231.8 M/s`, `0.984×`) in less than half the binary footprint (`16.24 KiB` vs `34.64 KB`, zero `libc`/`libm` imports). All engines are single-threaded; multi-core parallelism is out of scope for this `~5.7 ms` nationwide kernel.
   - **Portability:** `dist/hospwtp_arm64` targets macOS Apple Silicon (`arm64` + XNU `svc #0x80`) exclusively. Linux/x86-64/Windows users should compile the portable Scalar-C baseline `baselines/c/hospwtp_c.c`.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (hospwtp-silicon):** **No for general production (`0.98×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Statistical tie (`0.984×`, `5.68 ms` vs `5.59 ms` on Apple M5 Max) against matched strict-IEEE-754 NEON-C; Rust/C captures 100% of the `30.7×` speedup over NumPy. Virtually all of the speedup over scalar C (`1.48×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,634 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Hospital Merger WTP, Diversion & ΔHHI (228.2M evals/s)`) | **`5.68 ms`** (`1.00×`) | `5.59 ms` (**`0.98×`**) | `8.40 ms` (`1.48×`) | 174.43 ms (`30.7×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`16,634 B`**, `252` NEON/Q ops, **`0` libc/libm imports** | `34,640 B` (`clang`/LLVM; same backend as `rustc`) | ~`34.6 KB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — see [LICENSE](LICENSE).
